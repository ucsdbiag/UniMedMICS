"""
Script to run nnInteractive as an agentic segmentation model with multi-sourced prompts.
Modified from original inference_basic_script.py in nnInteractive.

- Handles multi-source (text, ICL, fused) and multi-view (axial, coronal, sagittal) prompts.
- Called per-class by the pipeline scripts (chained_pipeline_one_dataset.py / cross_dataset.py).
"""

# Setup paths to prioritize local source code
from setup_paths import setup_paths
setup_paths(['nnInteractive'])

import warnings
warnings.filterwarnings("ignore")

import os
import torch
import numpy as np
from nninteractive_inference_session import nnInteractiveInferenceSession
from utilities import compute_multiclass_dice, visualize_segmentation_slice

MODEL_DIR = "ckpt/nnInteractive_v1.0"  # Updated models may be available in the future
DEVICE = "cuda:0"

def run_nninteractive_with_multiprompts(
    query_image_path: str, 
    query_image_prompts: dict, 
    device: str, 
    include_positives: bool = True, 
    include_negatives: bool = True,
    prompt_mode: str = 'all',
    prompt_order: str = 'default',
) -> np.ndarray:
    """
    Run nnInteractive with multi-source, multi-view prompts.
    
    All prompts are loaded into interaction channels, then a single forward pass
    produces the refined segmentation. The initial segmentation occupies one channel,
    and subsequent prompts (points, scribbles, bboxes) occupy additional channels.
    
    Args:
        query_image_path: Path to the query image (.npz).
        query_image_prompts: Nested dictionary of prompts. Two structures supported:
        
            When prompt_source='per_source' (sources are 'text' and 'icl'):
            {
                'text': {
                    'slice_indices': {'axial': int, 'coronal': int, 'sagittal': int},
                    'bboxes': {'axial': [[d1,d2],[h1,h2],[w1,w2]], ...},
                    'bbox_areas': {'axial': int, ...},
                    'positive_points': {'axial': [N,3] array, ...},
                    'negative_points': {'axial': [N,3] array, ...},
                    'positive_scribbles': {'axial': [D,H,W] array, ...},
                    'negative_scribbles': {'axial': [D,H,W] array, ...},
                },
                'icl': { ... same structure ... },
                'initial_prediction': np.ndarray [D,H,W],
            }
            
            When prompt_source='fused' (single source 'fused'):
            {
                'fused': { ... same per-view structure as above ... },
                'initial_prediction': np.ndarray [D,H,W],
            }
            
        device: Device to use for inference (e.g. 'cuda', 'cuda:0').
        include_positives: Whether to include positive prompts (points, scribbles).
        include_negatives: Whether to include negative prompts (points, scribbles).
        prompt_mode: Controls which prompt types to feed. Options:
            'all'                 - initial_seg + points + scribbles + bboxes (default)
            'init_only'           - only initial_seg (no other prompts at all)
            'init_bbox'           - initial_seg + bboxes only
            'init_scribble_bbox'  - initial_seg + scribbles + bboxes (NO points)
            'init_point_bbox'     - initial_seg + points + bboxes (NO scribbles)
            'init_scribble_point' - initial_seg + scribbles + points (NO bboxes)
            'init_scribble'       - initial_seg + scribbles only (NO points, NO bboxes)
            'init_point'          - initial_seg + points only (NO scribbles, NO bboxes)
            'fused_best'          - initial_seg + best scribble + largest bbox (NO points)
            'fused_best_with_points' - same as fused_best but also includes points
        prompt_order: Controls the sequence in which prompt types are fed. Options:
            'default'    - scribbles → bboxes (init_seg always first)
            'bbox_first' - bboxes → scribbles
            'neg_first'  - negative scribbles → positive scribbles → bboxes
            'reversed'   - bboxes → negative scribbles → positive scribbles
    
    Returns:
        pred_segmentation: Predicted segmentation mask [D, H, W].
    """
    VALID_MODES = {'all', 'init_only', 'init_bbox', 'init_scribble_bbox', 'init_point_bbox',
                   'init_scribble_point', 'init_scribble', 'init_point', 'fused_best', 'fused_best_with_points'}
    if prompt_mode not in VALID_MODES:
        raise ValueError(f"prompt_mode must be one of {VALID_MODES}, got '{prompt_mode}'")
    
    VALID_ORDERS = {'default', 'bbox_first', 'neg_first', 'reversed'}
    if prompt_order not in VALID_ORDERS:
        raise ValueError(f"prompt_order must be one of {VALID_ORDERS}, got '{prompt_order}'")
    
    # Determine which sources are present in the prompt dict
    available_sources = [k for k in query_image_prompts if k not in ('initial_prediction',)]
    VIEWS = ['axial', 'coronal', 'sagittal']
    
    _fused_modes = ('fused_best', 'fused_best_with_points')
    use_points = prompt_mode in ('all', 'init_point_bbox', 'init_scribble_point', 'init_point', 'fused_best_with_points')
    use_scribbles = prompt_mode in ('all', 'init_scribble_bbox', 'init_scribble_point', 'init_scribble') or prompt_mode in _fused_modes
    use_bboxes = prompt_mode in ('all', 'init_bbox', 'init_scribble_bbox', 'init_point_bbox') or prompt_mode in _fused_modes
    
    # --- Initialize Inference Session ---
    session = nnInteractiveInferenceSession(
        device=torch.device(device),
        use_torch_compile=False,
        verbose=False,
        torch_n_threads=os.cpu_count(),
        do_autozoom=True,
        use_pinned_memory=True,
    )
    session.initialize_from_trained_model_folder(MODEL_DIR)
    
    # Load Input Image
    img_gt_npz = np.load(query_image_path, allow_pickle=True)
    image = img_gt_npz["imgs"]
    
    # Validate input dimensions
    if image.ndim != 4:
        image = image[None]  # (1, D, H, W)

    # Set Image to Session
    session.set_image(image)

    # --- Define Output Buffer ---
    target_tensor = torch.zeros(image.shape[1:], dtype=torch.uint8)  # Must be 3D 
    session.set_target_buffer(target_tensor)

    # --- 1. Add Initial Segmentation (always added) ---
    initial_prediction = query_image_prompts['initial_prediction']
    session.add_initial_seg_interaction(initial_prediction, run_prediction=False)

    # --- Define prompt-adding steps as callables for reordering ---
    def _add_points():
        if not use_points:
            return
        if include_positives:
            for source in available_sources:
                for view in VIEWS:
                    pos_points = query_image_prompts[source]['positive_points'][view]
                    for point in pos_points:
                        session.add_point_interaction(
                            tuple(int(c) for c in point),
                            include_interaction=True, run_prediction=False
                        )
        if include_negatives:
            for source in available_sources:
                for view in VIEWS:
                    neg_points = query_image_prompts[source]['negative_points'][view]
                    for point in neg_points:
                        session.add_point_interaction(
                            tuple(int(c) for c in point),
                            include_interaction=False, run_prediction=False
                        )

    def _add_pos_scribbles():
        if not use_scribbles or not include_positives:
            return
        if prompt_mode in _fused_modes:
            best_pos_scribble, best_pos_count, best_pos_view = None, 0, None
            pos_view_counts = {}
            for source in available_sources:
                for view in VIEWS:
                    s = query_image_prompts[source]['positive_scribbles'][view]
                    cnt = int(s.sum())
                    pos_view_counts[f"{source}/{view}"] = cnt
                    if cnt > best_pos_count:
                        best_pos_count = cnt
                        best_pos_scribble = s
                        best_pos_view = f"{source}/{view}"
            print(f"  [fused_best] Pos scribble voxels per view: {pos_view_counts}")
            print(f"  [fused_best] Selected pos scribble: {best_pos_view} ({best_pos_count} voxels)")
            if best_pos_scribble is not None and best_pos_count > 0:
                session.add_scribble_interaction(
                    best_pos_scribble, include_interaction=True, run_prediction=False
                )
        else:
            for source in available_sources:
                for view in VIEWS:
                    pos_scribble = query_image_prompts[source]['positive_scribbles'][view]
                    if pos_scribble.sum() > 0:
                        session.add_scribble_interaction(
                            pos_scribble, include_interaction=True, run_prediction=False
                        )

    def _add_neg_scribbles():
        if not use_scribbles or not include_negatives:
            return
        if prompt_mode in _fused_modes:
            best_neg_scribble, best_neg_count, best_neg_view = None, 0, None
            neg_view_counts = {}
            for source in available_sources:
                for view in VIEWS:
                    s = query_image_prompts[source]['negative_scribbles'][view]
                    cnt = int(s.sum())
                    neg_view_counts[f"{source}/{view}"] = cnt
                    if cnt > best_neg_count:
                        best_neg_count = cnt
                        best_neg_scribble = s
                        best_neg_view = f"{source}/{view}"
            print(f"  [fused_best] Neg scribble voxels per view: {neg_view_counts}")
            print(f"  [fused_best] Selected neg scribble: {best_neg_view} ({best_neg_count} voxels)")
            if best_neg_scribble is not None and best_neg_count > 0:
                session.add_scribble_interaction(
                    best_neg_scribble, include_interaction=False, run_prediction=False
                )
        else:
            for source in available_sources:
                for view in VIEWS:
                    neg_scribble = query_image_prompts[source]['negative_scribbles'][view]
                    if neg_scribble.sum() > 0:
                        session.add_scribble_interaction(
                            neg_scribble, include_interaction=False, run_prediction=False
                        )

    def _add_bboxes():
        if not use_bboxes:
            return
        all_bboxes = []
        for source in available_sources:
            for view in VIEWS:
                all_bboxes.append({
                    'bbox': query_image_prompts[source]['bboxes'][view],
                    'area': query_image_prompts[source]['bbox_areas'][view],
                    'view': f"{source}/{view}",
                })
        if prompt_mode in _fused_modes:
            largest = max(all_bboxes, key=lambda x: x['area'])
            bbox_areas = {b['view']: b['area'] for b in all_bboxes}
            print(f"  [fused_best] Bbox areas per view: {bbox_areas}")
            print(f"  [fused_best] Selected bbox: {largest['view']} (area={largest['area']})")
            session.add_bbox_interaction(
                largest['bbox'], include_interaction=True, run_prediction=False
            )
        else:
            all_bboxes.sort(key=lambda x: x['area'])
            for bbox_entry in all_bboxes:
                session.add_bbox_interaction(
                    bbox_entry['bbox'], include_interaction=True, run_prediction=False
                )

    # --- Determine prompt ordering ---
    # 'default':    pos_scribbles → neg_scribbles → bboxes (+ points interleaved at start)
    # 'bbox_first': bboxes → pos_scribbles → neg_scribbles
    # 'neg_first':  neg_scribbles → pos_scribbles → bboxes
    # 'reversed':   bboxes → neg_scribbles → pos_scribbles
    if prompt_order == 'default':
        _add_points()
        _add_pos_scribbles()
        _add_neg_scribbles()
        _add_bboxes()
    elif prompt_order == 'bbox_first':
        _add_bboxes()
        _add_points()
        _add_pos_scribbles()
        _add_neg_scribbles()
    elif prompt_order == 'neg_first':
        _add_neg_scribbles()
        _add_pos_scribbles()
        _add_points()
        _add_bboxes()
    elif prompt_order == 'reversed':
        _add_bboxes()
        _add_neg_scribbles()
        _add_pos_scribbles()
        _add_points()

    # --- 5. Run Model Prediction With All Interactions ---
    session._predict()

    # --- Retrieve Results ---
    pred_segmentation = session.target_buffer.clone().cpu().numpy() if isinstance(session.target_buffer, torch.Tensor) else session.target_buffer.copy()
    
    # Cleanup
    del session
    
    return pred_segmentation


######################################################################
# Legacy standalone demo (uses old flat prompt format, kept for reference)
######################################################################
    
if __name__ == "__main__":

    IMG_GT_NPZ_PATH = "/playpen-raid1/soumitri/autoprompt3dmedseg/datasets_npz/CHAOS_CT_Liver/8.npz"
    PROMPTS_NPZ_PATH = "/playpen-raid1/soumitri/autoprompt3dmedseg/agentic-seg/prompts/text_driven/8_class1_prompts.npz"
    OUTPUT_VIZ_PATH = "visualizations/8_class1_result.png"

    # --- Initialize Inference Session ---
    session = nnInteractiveInferenceSession(
        device=torch.device(DEVICE),  # Set inference device
        use_torch_compile=False,  # Experimental: Not tested yet
        verbose=False,
        torch_n_threads=os.cpu_count(),  # Use available CPU cores
        do_autozoom=True,  # Enables AutoZoom for better patching
        use_pinned_memory=True,  # Optimizes GPU memory transfers
    )
    session.initialize_from_trained_model_folder(MODEL_DIR)

    # Load Input Image (supports npz currently)
    img_gt_npz = np.load(IMG_GT_NPZ_PATH, allow_pickle=True)
    image        = img_gt_npz["imgs"]
    spacing      = tuple(img_gt_npz["spacing"])
    gt_mask      = img_gt_npz["gts"]

    # Extract Prompts from npz file
    prompts_npz = np.load(PROMPTS_NPZ_PATH, allow_pickle=True)
    bbox                = prompts_npz["bbox"]
    bbox_slice_idx      = prompts_npz["bbox_slice_idx"]
    initial_prediction  = prompts_npz["initial_prediction"]
    positive_points     = prompts_npz["positive_points"]
    negative_points     = prompts_npz["negative_points"]
    positive_scribble   = prompts_npz["positive_scribble"]
    negative_scribble   = prompts_npz["negative_scribble"]

    # Validate input dimensions
    if image.ndim != 4:
        image = image[None] # (1, D, H, W)

    # Set Image to Session
    session.set_image(image)

    # --- Define Output Buffer ---
    target_tensor = torch.zeros(image.shape[1:], dtype=torch.uint8)  # Must be 3D 
    session.set_target_buffer(target_tensor)

    # Add Initial Segmentation
    session.add_initial_seg_interaction(initial_prediction, run_prediction=False)

    # --- Interactions with the Model ---

    # Add Positive Points
    for point in positive_points:
        session.add_point_interaction(point, include_interaction=True, run_prediction=False)

    # Add Negative Points
    for point in negative_points:
        session.add_point_interaction(point, include_interaction=False, run_prediction=False)

    # Add Positive Scribble
    session.add_scribble_interaction(positive_scribble, include_interaction=True, run_prediction=False)

    # Add Negative Scribble
    session.add_scribble_interaction(negative_scribble, include_interaction=False, run_prediction=False)

    # Finally, Add Bounding Boxes
    session.add_bbox_interaction(bbox, include_interaction=True, run_prediction=False)

    # --- Run Model Prediction With All Interactions ---
    session._predict()

    # --- Retrieve Results ---
    pred_segmentation = session.target_buffer.clone().cpu().numpy() if isinstance(session.target_buffer, torch.Tensor) else session.target_buffer.copy()

    # --- Compute Dice Score ---
    _, _, initial_dice_score = compute_multiclass_dice(gt_mask, initial_prediction)
    _, _, final_dice_score = compute_multiclass_dice(gt_mask, pred_segmentation)

    # --- Print Results ---
    print(f"Initial Dice Score: {initial_dice_score}")
    print(f"Final Dice Score: {final_dice_score}")

    # --- Visualize Results ---
    visualize_segmentation_slice(
        image, initial_prediction, pred_segmentation, gt_mask, bbox_slice_idx, 
        output_path=OUTPUT_VIZ_PATH
    )
