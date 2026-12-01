import numpy as np
import pandas as pd
import os
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Any, Optional
from collections import defaultdict
import json
from scipy.ndimage import gaussian_filter
# Setup paths for local codebases - order matters!
from setup_paths import setup_paths
import sys
import argparse

# Set up ICL first (needs Weak-ICL utils)
setup_paths(['ICL'])

from dataset import IntraDatasetSupportQueryPairs

from atlas_driven_prompts import register_with_icon
from atlas_driven_prompts import (
    majority_vote_fusion,
    mean_probability_fusion,
    variance_of_atlas_outputs,
)
from icl_driven_prompts import dense_incontextseg_prediction

# Clear any cached utils module
import importlib
if 'utils' in sys.modules:
    del sys.modules['utils']

# Ensure BiomedParseV2 is in path BEFORE importing text_driven_prompts
setup_paths(['BiomedParseV2'])
from text_driven_prompts import initialize_biomedparse_v2_model, predict_ROI_from_biomedparse_v2
from feature_similarity_driven_prompts import feature_similarity_prediction, load_anatomix

from quality_assessment import DiceQANet, preprocess as qc_preprocess, load_model as load_qc_model
QC_CKPT_CT, QC_CKPT_MRI = "ckpt/qc_regressor/qc_ct_epch33.ckpt", "ckpt/qc_regressor/qc_mri_epch08.ckpt"

from regions_to_prompts import *
from nnInteractive_inference_multiprompts import run_nninteractive_with_multiprompts

def compute_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Compute Dice score between binary predictions and ground truth."""
    pred_binary = (pred > 0).astype(np.float32)
    gt_binary = (gt > 0).astype(np.float32)
    
    intersection = np.sum(pred_binary * gt_binary)
    union = np.sum(pred_binary) + np.sum(gt_binary)
    
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    
    dice = 2.0 * intersection / union
    return float(dice)


def mask_to_soft_prob(mask: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """
    Convert binary mask to soft probability map via Gaussian blur.
    Smooths edges but keeps interior high; avoids logit explosion in fusion.
    
    Args:
        mask: Binary mask (D, H, W), values 0/1
        sigma: Gaussian blur sigma
    
    Returns:
        Soft probability map (D, H, W) in [0, 1]
    """
    mask_binary = (mask > 0.5).astype(np.float32)
    if mask_binary.sum() == 0:
        return np.zeros_like(mask, dtype=np.float32)
    soft = gaussian_filter(mask_binary, sigma=sigma)
    if soft.max() > 0:
        soft = soft / soft.max()
    return soft.astype(np.float32)


def compute_source_quality(image: np.ndarray, prob_map: np.ndarray) -> float:
    """
    Compute an image-aware quality score for a single source's probability map.
    Uses three hyperparameter-free metrics:
      1. Fisher intensity separability: does the mask capture a tissue-consistent
         region whose intensities are distinct from the background?
      2. Spatial coherence: is the prediction a single connected structure?
      3. Prediction sharpness: how decisive are the probabilities?

    The key advantage over mask-only confidence metrics: the Fisher score uses
    the actual image to assess whether the predicted region makes anatomical
    sense.  A displaced-but-confident prediction will score LOW because it
    captures mixed tissues with poor intensity separability.

    Args:
        image: 3D image volume [D, H, W]
        prob_map: 3D probability map [D, H, W], values in [0, 1]

    Returns:
        Scalar quality score (un-normalized; used as logit for softmax weighting).
    """
    from scipy.ndimage import label as cc_label

    binary = (prob_map > 0.5).astype(np.uint8)
    fg_count = int(np.sum(binary))

    # (1) Fisher intensity separability  (IMAGE-AWARE — the key new metric)
    if fg_count == 0 or fg_count == binary.size:
        fisher = 0.0
    else:
        fg_vals = image[binary > 0]
        bg_vals = image[binary == 0]
        mu_fg, mu_bg = float(fg_vals.mean()), float(bg_vals.mean())
        var_fg, var_bg = float(fg_vals.var()), float(bg_vals.var())
        fisher = (mu_fg - mu_bg) ** 2 / (var_fg + var_bg + 1e-8)

    # (2) Spatial coherence: largest connected component / total foreground
    if fg_count == 0:
        coherence = 0.0
    else:
        labeled, num_cc = cc_label(binary)
        largest_cc = max(int(np.sum(labeled == i)) for i in range(1, num_cc + 1))
        coherence = largest_cc / fg_count

    # (3) Prediction sharpness: mean distance from 0.5 (scaled to [0, 1])
    sharpness = float(np.mean(2.0 * np.abs(prob_map - 0.5)))

    quality = fisher * coherence * sharpness
    return quality


def predict_qc_from_arrays(image: np.ndarray, mask: np.ndarray,
                           qc_model: nn.Module, device: str = "cuda") -> float:
    """Run QC regressor on numpy arrays. Returns predicted Dice in [0,1]."""
    import torch
    mask_bin = (mask > 0.5).astype(np.float32)
    if mask_bin.sum() == 0:
        return 0.0
    x = qc_preprocess(image, mask_bin).to(device)
    with torch.no_grad():
        dice_pred, _ = qc_model(x)
    return float(dice_pred.cpu())


def load_npz_data(npz_path: str) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """Load image, ground truth, and spacing from npz file."""
    data = np.load(npz_path, allow_pickle=True)
    imgs = data['imgs'].astype(np.float32)  # (D, H, W)
    gts = data['gts'].astype(np.uint8)    # (D, H, W)
    
    # Get spacing if available, otherwise default
    if 'spacing' in data:
        spacing = tuple(data['spacing'])
    else:
        spacing = (1.0, 1.0, 1.0)
    
    return imgs, gts, spacing


def run_chained_pipeline(
    query_path: str,
    support_paths: List[str],
    class_idx: int,
    text_prompt: str,
    modality: str,
    registration_network: str = 'unigradicon',
    registration_io_steps: int = 75,
    registration_learning_rate: float = 8e-5,
    icl_resize_shape: Tuple[int, int, int] = (192, 192, 192),
    icl_model: str = 'weak_ICL',
    text_fg_threshold: float = 0.7,
    text_uncertain_range: Tuple[float, float] = (0.4, 0.7),
    feat_sim_method: str = 'nps',
    feat_sim_fg_threshold: float = 0.7,
    feat_sim_uncertain_range: Tuple[float, float] = (0.0, 0.5),
    device: str = 'cuda',
    biomedparse_model: Optional[Any] = None,
    anatomix_model: Optional[Any] = None,
    enabled_branches: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Step 1: Get outputs from registration, ICL, text-driven, and feature similarity methods.
    """
    ALL_BRANCHES = ['registration', 'icl', 'text', 'feat_sim']
    if enabled_branches is None:
        enabled_branches = ALL_BRANCHES
    
    # Load query data
    query_img, query_gt, query_spacing = load_npz_data(query_path)
    query_shape = query_img.shape
    
    # Load support data
    support_data = [load_npz_data(sp) for sp in support_paths]
    support_imgs = [d[0] for d in support_data]
    support_gts = [d[1] for d in support_data]
    support_spacings = [d[2] for d in support_data]
    
    # class filtering
    query_gt = (query_gt == class_idx).astype(np.uint8)
    support_gts = [(support_gt == class_idx).astype(np.uint8) for support_gt in support_gts]
    
    # Convert modality to lowercase for registration
    modality_lower = modality.lower()
    if modality_lower == 'ct':
        fixed_modality = 'ct'
        moving_modality = 'ct'
    elif modality_lower in ['mri', 't1', 't2']:
        fixed_modality = 'mri'
        moving_modality = 'mri'
    else:
        fixed_modality = 'ct'  # default
        moving_modality = 'ct'
    
    # 1. Registration outputs (one per support-query pair)
    registration_outputs = []
    if 'registration' in enabled_branches:
        try:
            for i, (support_img, support_gt, support_spacing) in enumerate(zip(support_imgs, support_gts, support_spacings)):
                warped_seg = register_with_icon(
                    network_type=registration_network,
                    fixed_image=query_img,
                    moving_image=support_img,
                    moving_segmentation=support_gt,
                    fixed_modality=fixed_modality,
                    moving_modality=moving_modality,
                    fixed_spacing=query_spacing,
                    moving_spacing=support_spacing,
                    finetune_steps=registration_io_steps if registration_io_steps > 0 else None,
                    io_learning_rate=registration_learning_rate,
                )
                # Ensure binary
                warped_seg_binary = (warped_seg > 0).astype(np.uint8)
                registration_outputs.append(warped_seg_binary)
                
            # 1.1 Multi-atlas fusion of registration outputs
            fused_majority, fused_mean, fused_variance = (
                majority_vote_fusion(registration_outputs),
                mean_probability_fusion(registration_outputs),
                variance_of_atlas_outputs(registration_outputs),
            )
            assert fused_majority.shape == fused_mean.shape == fused_variance.shape == query_shape, f"Fused shapes {fused_majority.shape}, {fused_mean.shape}, {fused_variance.shape} != query shape {query_shape}, respectively"
        except Exception as e:
            print(f"  Registration failed: {e}")
            registration_outputs, fused_majority, fused_mean, fused_variance = (
                [np.zeros_like(query_img, dtype=np.uint8) for _ in range(len(support_imgs))],
                np.zeros_like(query_img, dtype=np.uint8),
                np.zeros_like(query_img, dtype=np.uint8),
                np.zeros_like(query_img, dtype=np.uint8),
            )
    else:
        registration_outputs, fused_majority, fused_mean, fused_variance = (
            [np.zeros_like(query_img, dtype=np.uint8) for _ in range(len(support_imgs))],
            np.zeros_like(query_img, dtype=np.uint8),
            np.zeros_like(query_img, dtype=np.uint8),
            np.zeros_like(query_img, dtype=np.uint8),
        )
        
    # 2. ICL output (all supports stacked)
    if 'icl' in enabled_branches:
        try:
            icl_probs, icl_fg, icl_uncertain = dense_incontextseg_prediction(
                query_image=query_img,
                support_images=support_imgs,
                support_segmentations=support_gts,
                resize_shape=icl_resize_shape,
                icl_model=icl_model,
                device=device,
            )
            assert icl_probs.shape == query_shape, f"ICL output shape {icl_probs.shape} != query shape {query_shape}"
        except Exception as e:
            print(f"  ICL prediction failed: {e}")
            icl_probs = np.zeros_like(query_img, dtype=np.float32)
            icl_fg = np.zeros_like(query_img, dtype=bool)
            icl_uncertain = np.zeros_like(query_img, dtype=bool)
    else:
        icl_probs = np.zeros_like(query_img, dtype=np.float32)
        icl_fg = np.zeros_like(query_img, dtype=bool)
        icl_uncertain = np.zeros_like(query_img, dtype=bool)
    
    # 3. Text-driven outputs (probabilities, FG mask, uncertain mask)
    if 'text' in enabled_branches:
        print(f"  Current Text prompt: {text_prompt}")
        try:
            if biomedparse_model is None:
                biomedparse_model = initialize_biomedparse_v2_model(device)
            
            text_probs, text_fg, text_uncertain = predict_ROI_from_biomedparse_v2(
                model=biomedparse_model,
                query_image=query_img,
                text_prompt=text_prompt,
                device=device,
                fg_threshold=text_fg_threshold,
                uncertain_prob_range=text_uncertain_range,
            )
            assert text_probs.shape == query_shape, f"Text prob shape {text_probs.shape} != query shape {query_shape}"
            assert text_fg.shape == query_shape, f"Text FG shape {text_fg.shape} != query shape {query_shape}"
            assert text_uncertain.shape == query_shape, f"Text uncertain shape {text_uncertain.shape} != query shape {query_shape}"
        except Exception as e:
            print(f"  Text-driven prediction failed: {e}")
            text_probs = np.zeros_like(query_img, dtype=np.float32)
            text_fg = np.zeros_like(query_img, dtype=bool)
            text_uncertain = np.zeros_like(query_img, dtype=bool)
    else:
        text_probs = np.zeros_like(query_img, dtype=np.float32)
        text_fg = np.zeros_like(query_img, dtype=bool)
        text_uncertain = np.zeros_like(query_img, dtype=bool)
    
    # 4. Feature similarity outputs (one-shot: use first support)
    if 'feat_sim' in enabled_branches:
        try:
            feat_sim_probs, feat_sim_fg, feat_sim_uncertain = feature_similarity_prediction(
                query_image=query_img,
                support_image=support_imgs[0],
                support_mask=support_gts[0],
                model=anatomix_model,
                device=device,
                method=feat_sim_method,
                fg_threshold=feat_sim_fg_threshold,
                uncertain_range=feat_sim_uncertain_range,
            )
            assert feat_sim_probs.shape == query_shape, f"FeatSim shape {feat_sim_probs.shape} != query shape {query_shape}"
        except Exception as e:
            print(f"  Feature similarity prediction failed: {e}")
            feat_sim_probs = np.zeros_like(query_img, dtype=np.float32)
            feat_sim_fg = np.zeros_like(query_img, dtype=bool)
            feat_sim_uncertain = np.zeros_like(query_img, dtype=bool)
    else:
        feat_sim_probs = np.zeros_like(query_img, dtype=np.float32)
        feat_sim_fg = np.zeros_like(query_img, dtype=bool)
        feat_sim_uncertain = np.zeros_like(query_img, dtype=bool)
    
    return {
        'registration_outputs': registration_outputs,
        'registration_fused_majority': fused_majority,
        'registration_fused_mean': fused_mean,
        'registration_fused_variance': fused_variance,
        'icl_probabilities': icl_probs,
        'icl_fg_mask': icl_fg,
        'icl_uncertain_mask': icl_uncertain,
        'text_probabilities': text_probs,
        'text_fg_mask': text_fg,
        'text_uncertain_mask': text_uncertain,
        'feat_sim_probabilities': feat_sim_probs,
        'feat_sim_fg_mask': feat_sim_fg,
        'feat_sim_uncertain_mask': feat_sim_uncertain,
        'query_shape': query_shape,
        'query_gt': query_gt,
        'query_image': query_img,
    }


def validate_and_compute_dice(
    outputs: Dict[str, Any],
    query_gt: np.ndarray,
    icl_threshold: float = 0.55,
    text_threshold: float = 0.5,
    regis_mean_threshold: float = 0.5,
    feat_sim_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Validate shapes and compute Dice scores."""
    query_shape = outputs['query_shape']
    results = {
        'shape_validation': {},
        'dice_scores': {},
    }
    
    assert query_gt.shape == query_shape, f"GT shape {query_gt.shape} != query shape {query_shape}"
    results['shape_validation']['query_gt'] = query_gt.shape == query_shape
    
    # Registration outputs
    for i, reg_out in enumerate(outputs['registration_outputs']):
        shape_ok = reg_out.shape == query_shape
        results['shape_validation'][f'registration_{i}'] = shape_ok
        if shape_ok:
            dice = compute_dice(reg_out, query_gt)
            results['dice_scores'][f'registration_{i}'] = dice
    dice = compute_dice(outputs['registration_fused_majority'], query_gt)
    results['dice_scores']['registration_fused_majority'] = dice
    registration_mean_binary = (outputs['registration_fused_mean'] > regis_mean_threshold).astype(np.uint8)
    dice = compute_dice(registration_mean_binary, query_gt)
    results['dice_scores']['registration_fused_mean'] = dice
    
    # ICL output
    icl_shape_ok = outputs['icl_probabilities'].shape == query_shape
    results['shape_validation']['icl'] = icl_shape_ok
    if icl_shape_ok:
        icl_binary = (outputs['icl_probabilities'] > icl_threshold).astype(np.uint8)
        dice = compute_dice(icl_binary, query_gt)
        results['dice_scores']['icl'] = dice
    
    # Text-driven outputs
    text_prob_shape_ok = outputs['text_probabilities'].shape == query_shape
    results['shape_validation']['text_probabilities'] = text_prob_shape_ok
    if text_prob_shape_ok:
        text_binary = (outputs['text_probabilities'] > text_threshold).astype(np.uint8)
        dice = compute_dice(text_binary, query_gt)
        results['dice_scores']['text_probabilities'] = dice
    
    text_fg_shape_ok = outputs['text_fg_mask'].shape == query_shape
    results['shape_validation']['text_fg_mask'] = text_fg_shape_ok
    if text_fg_shape_ok:
        dice = compute_dice(outputs['text_fg_mask'].astype(np.uint8), query_gt)
        results['dice_scores']['text_fg_mask'] = dice
    
    text_uncertain_shape_ok = outputs['text_uncertain_mask'].shape == query_shape
    results['shape_validation']['text_uncertain_mask'] = text_uncertain_shape_ok
    if text_uncertain_shape_ok:
        dice = compute_dice(outputs['text_uncertain_mask'].astype(np.uint8), query_gt)
        results['dice_scores']['text_uncertain_mask'] = dice
    
    # Feature similarity outputs
    feat_sim_prob_shape_ok = outputs['feat_sim_probabilities'].shape == query_shape
    results['shape_validation']['feat_sim'] = feat_sim_prob_shape_ok
    if feat_sim_prob_shape_ok:
        feat_sim_binary = (outputs['feat_sim_probabilities'] > feat_sim_threshold).astype(np.uint8)
        dice = compute_dice(feat_sim_binary, query_gt)
        results['dice_scores']['feat_sim'] = dice
        dice_fg = compute_dice(outputs['feat_sim_fg_mask'].astype(np.uint8), query_gt)
        results['dice_scores']['feat_sim_fg_mask'] = dice_fg
    
    # All-fused initial segmentation
    all_fused_shape_ok = outputs['all_fused_initial_segmentation'].shape == query_shape
    results['shape_validation']['all_fused_initial_segmentation'] = all_fused_shape_ok
    if all_fused_shape_ok:
        dice = compute_dice(outputs['all_fused_initial_segmentation'].astype(np.uint8), query_gt)
        results['dice_scores']['all_fused_initial_segmentation'] = dice
        
    # nnInteractive output
    nninteractive_shape_ok = outputs['nninteractive_pred_segmentation'].shape == query_shape
    results['shape_validation']['nninteractive_pred_segmentation'] = nninteractive_shape_ok
    if nninteractive_shape_ok:
        dice = compute_dice(outputs['nninteractive_pred_segmentation'].astype(np.uint8), query_gt)
        results['dice_scores']['nninteractive_pred_segmentation'] = dice
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--num_support', type=int, default=1)
    parser.add_argument('--samplings_per_query', type=int, default=5)
    parser.add_argument('--classes', type=int, nargs='+', default=[1])
    parser.add_argument('--max_queries', type=int, default=None,
                        help='Limit evaluation to first N queries (for val set tuning)')
    parser.add_argument('--skip_queries', type=int, default=0,
                        help='Skip first N queries (for test set after val tuning)')
    parser.add_argument('--registration_network', type=str, default='unigradicon')
    parser.add_argument('--registration_io_steps', type=int, default=75)
    parser.add_argument('--registration_learning_rate', type=float, default=8e-5)
    parser.add_argument('--include_positives', action='store_true', default=True,
                        help='Include positive prompts (scribbles, points). Default: True.')
    parser.add_argument('--no_include_positives', action='store_false', dest='include_positives',
                        help='Disable positive prompts.')
    parser.add_argument('--include_negatives', action='store_true', default=False,
                        help='Include negative prompts (scribbles, points). Default: False.')
    parser.add_argument('--no_include_negatives', action='store_false', dest='include_negatives',
                        help='Disable negative prompts.')
    parser.add_argument('--prompt_mode', type=str, default='fused_best',
                        choices=['all', 'init_only', 'init_bbox', 'init_scribble_bbox', 'init_point_bbox',
                                 'init_scribble_point', 'init_scribble', 'init_point', 'ablation',
                                 'fused_best', 'fused_best_with_points'],
                        help='Which prompt types to feed nnInteractive. "fused_best" uses best scribble+largest bbox. "fused_best_with_points" adds points too.')
    parser.add_argument('--prompt_order', type=str, default='default',
                        choices=['default', 'bbox_first', 'neg_first', 'reversed'],
                        help='Order in which prompts are fed to nnInteractive (default: pos_scribble→neg_scribble→bbox).')
    parser.add_argument('--prompt_source', type=str, default='per_source',
                        choices=['per_source', 'fused'],
                        help='Where to generate prompts from. "per_source": text+icl separately (default). "fused": from fused initial seg only.')
    parser.add_argument('--fusion_mode', type=str, default='mean',
                        choices=['mean', 'confidence_weighted'],
                        help='How to fuse source probability maps. "mean": equal-weight average (default). "confidence_weighted": auto-weighted by source quality.')
    parser.add_argument('--eval_output_dir', type=str, default='eval/evals_02-10',
                        help='Output directory for evaluation JSON/CSV. Default: eval/evals_02-10.')
    parser.add_argument('--feat_sim_fg_threshold', type=float, default=0.7,
                        help='Feat. sim. foreground mask: prob > this (default 0.7).')
    parser.add_argument('--feat_sim_uncertain_lo', type=float, default=0.0,
                        help='Feat. sim. uncertain band lower bound (strict >).')
    parser.add_argument('--feat_sim_uncertain_hi', type=float, default=0.5,
                        help='Feat. sim. uncertain band upper bound (inclusive).')
    parser.add_argument('--feat_sim_prob_dice_threshold', type=float, default=0.5,
                        help='Dice key feat_sim: binarize probabilities at this (default 0.5).')
    parser.add_argument('--branches', type=str, nargs='+', default=None,
                        choices=['registration', 'icl', 'text', 'feat_sim'],
                        help='Subset of branches to enable. Default (None) = all branches. E.g., --branches registration icl')
    parser.add_argument('--disable_qc', action='store_true', default=False,
                        help='Disable QC-based branch gating. Default: QC gating ON (branches with predicted Dice < 0.5 excluded from fusion).')
    parser.add_argument('--qc_threshold', type=float, default=0.5,
                        help='QC gating threshold: branches with predicted Dice below this are excluded (default 0.5).')
    args = parser.parse_args()

    # Test configuration
    dataset_name = args.dataset
    num_support = args.num_support
    samplings_per_query = args.samplings_per_query
    classes = args.classes
    registration_network = args.registration_network
    registration_io_steps = args.registration_io_steps
    registration_learning_rate = args.registration_learning_rate
    include_positives = args.include_positives
    include_negatives = args.include_negatives
    prompt_mode = args.prompt_mode
    prompt_source = args.prompt_source
    fusion_mode = args.fusion_mode
    eval_output_dir = args.eval_output_dir
    
    # prompt generation parameters
    bbox_padding = 5
    bbox_min_size = 64
    bbox_max_size = 256
    num_pos_points = 5
    num_neg_points = 5
    point_sampling_method = "fps"
    neg_upper_prob_bound = 0.5
    
    os.makedirs(eval_output_dir, exist_ok=True)
    eval_report_path = f"{eval_output_dir}/{dataset_name}-IO={registration_io_steps}_src={prompt_source}_mode={prompt_mode}"
    if args.prompt_order != 'default':
        eval_report_path += f"_order={args.prompt_order}"
    if fusion_mode != 'mean':
        eval_report_path += f"_fusion={fusion_mode}"
    if include_positives:
        eval_report_path += "+positives"
    if include_negatives:
        eval_report_path += "+negatives"
    eval_report_path += (
        f"_featsim_fg{args.feat_sim_fg_threshold}_unc{args.feat_sim_uncertain_lo}-{args.feat_sim_uncertain_hi}"
    )
    eval_report_path += "_noqc" if args.disable_qc else "_qc"
    if args.branches is not None:
        eval_report_path += f"_branches={'_'.join(sorted(args.branches))}"
    
    # Detect device
    device = "cuda"
    
    print(f"\nInitializing dataset: {dataset_name}")
    print(f"  num_support={num_support}, samplings_per_query={samplings_per_query}")
    print(f"  Registration: {registration_network} with {registration_io_steps} IO steps")
    print(f"  Prompt source: {prompt_source}, Prompt mode: {prompt_mode}")
    print(f"  Fusion mode: {fusion_mode}")
    print(f"  Feat.sim. fg>{args.feat_sim_fg_threshold}, uncertain in "
          f"({args.feat_sim_uncertain_lo}, {args.feat_sim_uncertain_hi}]")
    print(f"  QC gating: {'DISABLED' if args.disable_qc else f'ENABLED (threshold={args.qc_threshold})'}")
    print(f"  Branches: {args.branches if args.branches else 'ALL (default)'}")
    print(f"  Device: {device}\n")
    
    # Initialize dataset
    pairs = IntraDatasetSupportQueryPairs(
        dataset_name=dataset_name,
        num_support=num_support,
        samplings_per_query=samplings_per_query,
        seed=42,
    )
    
    # pairs = pairs[:2] # for testing
    
    # Initialize all models once (reuse across queries)
    print("Initializing BiomedParse model...")
    biomedparse_model = initialize_biomedparse_v2_model(device)
    print("BiomedParse model loaded.")
    
    print("Initializing Anatomix model...")
    anatomix_model = load_anatomix(device=device)
    print("Anatomix model loaded.")
    
    print("Initializing QC regressor model...")
    qc_model = load_qc_model(
        checkpoint_path=QC_CKPT_CT if pairs.modality == 'CT' else QC_CKPT_MRI,
        device=torch.device(device),
    )
    print("QC regressor model loaded.\n")
    
    # Collect all results
    all_results = []
    
    # Apply val/test split if specified
    query_pairs = list(pairs)
    if args.skip_queries > 0:
        query_pairs = query_pairs[args.skip_queries:]
    if args.max_queries is not None:
        query_pairs = query_pairs[:args.max_queries]
    
    # Process first N query samples
    for query_idx, pairing in enumerate(query_pairs):
        query_path = pairing['query_path']
        query_name = os.path.basename(query_path)
        metadata = pairing['metadata']
        
        print(f"Query {query_idx + 1}/{len(query_pairs)}: {query_name}")
        print(f"  Modality: {metadata['modality']}")
        
        # Process each support set
        for sampling_idx, (support_set, prompts) in enumerate(zip(pairing['support_sets'], pairing['prompts'])):
            print(f"  Sampling {sampling_idx + 1}/{samplings_per_query}")
            for class_idx in classes:
                print(f"  Class {class_idx}: {metadata['classes'][str(class_idx)]}")
                text_prompt_current_class = prompts[str(class_idx)]
                try:
                    # Run Step 1: Get all outputs
                    outputs = run_chained_pipeline(
                        query_path=query_path,
                        support_paths=support_set,
                        class_idx=class_idx,
                        text_prompt=text_prompt_current_class,
                        modality=metadata['modality'],
                        registration_network=registration_network,
                        registration_io_steps=registration_io_steps,
                        registration_learning_rate=registration_learning_rate,
                        device=device,
                        biomedparse_model=biomedparse_model,
                        anatomix_model=anatomix_model,
                        feat_sim_fg_threshold=args.feat_sim_fg_threshold,
                        feat_sim_uncertain_range=(
                            args.feat_sim_uncertain_lo,
                            args.feat_sim_uncertain_hi,
                        ),
                        enabled_branches=args.branches,
                    )
                    
                    ###### Step 2: regions_to_prompts.py calling (multiview) ######
                    
                    text_probs = outputs['text_probabilities']
                    text_fg = outputs['text_fg_mask']
                    text_uncertain = outputs['text_uncertain_mask']
                    icl_probs = outputs['icl_probabilities']
                    icl_fg = outputs['icl_fg_mask']
                    icl_uncertain = outputs['icl_uncertain_mask']
                    feat_sim_probs = outputs['feat_sim_probabilities']
                    feat_sim_fg = outputs['feat_sim_fg_mask']
                    feat_sim_uncertain = outputs['feat_sim_uncertain_mask']
                    
                    multi_atlas_probs = mask_to_soft_prob(outputs['registration_fused_majority'], sigma=2.0)
                    query_image = outputs['query_image']
                    
                    # QC scoring for individual branches (before fusion, used for gating)
                    qc_scores = {}
                    qc_scores['qc_registration'] = predict_qc_from_arrays(query_image, outputs['registration_fused_majority'].astype(np.uint8), qc_model, device)
                    qc_scores['qc_icl'] = predict_qc_from_arrays(query_image, outputs['icl_fg_mask'].astype(np.uint8), qc_model, device)
                    qc_scores['qc_text'] = predict_qc_from_arrays(query_image, outputs['text_fg_mask'].astype(np.uint8), qc_model, device)
                    qc_scores['qc_feat_sim'] = predict_qc_from_arrays(query_image, outputs['feat_sim_fg_mask'].astype(np.uint8), qc_model, device)
                    print(f"    Branch QC: reg={qc_scores['qc_registration']:.4f}, icl={qc_scores['qc_icl']:.4f}, "
                          f"text={qc_scores['qc_text']:.4f}, feat_sim={qc_scores['qc_feat_sim']:.4f}")
                    
                    # QC gating: filter branches with predicted Dice < 0.5
                    all_branch_names = ['registration', 'icl', 'text', 'feat_sim']
                    all_branch_probs = [multi_atlas_probs, icl_probs, text_probs, feat_sim_probs]
                    all_branch_qc_keys = ['qc_registration', 'qc_icl', 'qc_text', 'qc_feat_sim']
                    
                    # Filter to only enabled branches
                    if args.branches is not None:
                        keep = [(n, p, k) for n, p, k in zip(all_branch_names, all_branch_probs, all_branch_qc_keys) if n in args.branches]
                        all_branch_names = [x[0] for x in keep]
                        all_branch_probs = [x[1] for x in keep]
                        all_branch_qc_keys = [x[2] for x in keep]
                    
                    if not args.disable_qc:
                        QC_GATE_THRESHOLD = args.qc_threshold
                        active = [(n, p) for n, p, k in zip(all_branch_names, all_branch_probs, all_branch_qc_keys)
                                  if qc_scores[k] >= QC_GATE_THRESHOLD]
                        if not active:
                            active = list(zip(all_branch_names, all_branch_probs))
                            print(f"    [QC gating] All branches below threshold — fallback to all")
                        active_names = [a[0] for a in active]
                        active_probs_list = [a[1] for a in active]
                        filtered_names = [n for n in all_branch_names if n not in active_names]
                    else:
                        active_names = list(all_branch_names)
                        active_probs_list = list(all_branch_probs)
                        filtered_names = []
                    
                    n_active = len(active_probs_list)
                    if not args.disable_qc:
                        print(f"    [QC gating] Active ({n_active}/{len(all_branch_names)}): {active_names}")
                        if filtered_names:
                            print(f"    [QC gating] Filtered: {filtered_names}")
                    
                    # Fuse active branches
                    if fusion_mode == 'confidence_weighted':
                        active_qualities = [compute_source_quality(query_image, p) for p in active_probs_list]
                        scores = np.array(active_qualities)
                        spread = float(scores.max() - scores.min())
                        T = 1.0 / (spread + 0.1)
                        shifted = (scores - scores.max()) / T
                        exp_scores = np.exp(shifted)
                        weights = exp_scores / exp_scores.sum()
                        print(f"    [confidence_weighted] branches: {active_names}, weights: {[f'{w:.3f}' for w in weights]}")
                        all_fused_probs = sum(float(w) * p for w, p in zip(weights, active_probs_list))
                    else:
                        # default
                        all_fused_probs = np.mean(active_probs_list, axis=0)
                    
                    fused_uncertain_lo = min(1.0 / n_active, 0.49)
                    
                    all_fused_initial_segmentation = (all_fused_probs > 0.5).astype(np.uint8)
                    outputs['all_fused_initial_segmentation'] = all_fused_initial_segmentation
                    
                    if prompt_source == 'fused':
                        fused_fg = all_fused_initial_segmentation.astype(bool)
                        fused_uncertain = np.logical_and(all_fused_probs > fused_uncertain_lo, all_fused_probs <= 0.5)
                        
                        fused_prompts = generate_prompts_multiview_per_view(
                            fg_mask=fused_fg,
                            uncertain_mask=fused_uncertain,
                            probs=all_fused_probs,
                            bbox_padding=bbox_padding,
                            bbox_min_size=bbox_min_size,
                            bbox_max_size=bbox_max_size,
                            num_pos_points=num_pos_points,
                            num_neg_points=num_neg_points,
                            point_sampling_method=point_sampling_method,
                            neg_upper_prob_bound=neg_upper_prob_bound,
                        )
                        
                        prompts_for_nninteractive = {
                            'fused': {
                                'slice_indices': fused_prompts['slice_indices'],
                                'bboxes': fused_prompts['bboxes'],
                                'bbox_areas': fused_prompts['bbox_areas'],
                                'positive_points': fused_prompts['positive_points'],
                                'negative_points': fused_prompts['negative_points'],
                                'positive_scribbles': fused_prompts['positive_scribbles'],
                                'negative_scribbles': fused_prompts['negative_scribbles'],
                            },
                            'initial_prediction': all_fused_initial_segmentation,
                        }
                    else:
                        text_prompts = generate_prompts_multiview_per_view(
                            fg_mask=text_fg,
                            uncertain_mask=text_uncertain,
                            probs=text_probs,
                            bbox_padding=bbox_padding,
                            bbox_min_size=bbox_min_size,
                            bbox_max_size=bbox_max_size,
                            num_pos_points=num_pos_points,
                            num_neg_points=num_neg_points,
                            point_sampling_method=point_sampling_method,
                            neg_upper_prob_bound=neg_upper_prob_bound,
                        )
                        
                        icl_prompts = generate_prompts_multiview_per_view(
                            fg_mask=icl_fg,
                            uncertain_mask=icl_uncertain,
                            probs=icl_probs,
                            bbox_padding=bbox_padding,
                            bbox_min_size=bbox_min_size,
                            bbox_max_size=bbox_max_size,
                            num_pos_points=num_pos_points,
                            num_neg_points=num_neg_points,
                            point_sampling_method=point_sampling_method,
                            neg_upper_prob_bound=neg_upper_prob_bound,
                        )
                        
                        feat_sim_prompts = generate_prompts_multiview_per_view(
                            fg_mask=feat_sim_fg,
                            uncertain_mask=feat_sim_uncertain,
                            probs=feat_sim_probs,
                            bbox_padding=bbox_padding,
                            bbox_min_size=bbox_min_size,
                            bbox_max_size=bbox_max_size,
                            num_pos_points=num_pos_points,
                            num_neg_points=num_neg_points,
                            point_sampling_method=point_sampling_method,
                            neg_upper_prob_bound=neg_upper_prob_bound,
                        )
                        
                        prompts_for_nninteractive = {
                            'text': {
                                'slice_indices': text_prompts['slice_indices'],
                                'bboxes': text_prompts['bboxes'],
                                'bbox_areas': text_prompts['bbox_areas'],
                                'positive_points': text_prompts['positive_points'],
                                'negative_points': text_prompts['negative_points'],
                                'positive_scribbles': text_prompts['positive_scribbles'],
                                'negative_scribbles': text_prompts['negative_scribbles'],
                            },
                            'icl': {
                                'slice_indices': icl_prompts['slice_indices'],
                                'bboxes': icl_prompts['bboxes'],
                                'bbox_areas': icl_prompts['bbox_areas'],
                                'positive_points': icl_prompts['positive_points'],
                                'negative_points': icl_prompts['negative_points'],
                                'positive_scribbles': icl_prompts['positive_scribbles'],
                                'negative_scribbles': icl_prompts['negative_scribbles'],
                            },
                            'feat_sim': {
                                'slice_indices': feat_sim_prompts['slice_indices'],
                                'bboxes': feat_sim_prompts['bboxes'],
                                'bbox_areas': feat_sim_prompts['bbox_areas'],
                                'positive_points': feat_sim_prompts['positive_points'],
                                'negative_points': feat_sim_prompts['negative_points'],
                                'positive_scribbles': feat_sim_prompts['positive_scribbles'],
                                'negative_scribbles': feat_sim_prompts['negative_scribbles'],
                            },
                            'initial_prediction': all_fused_initial_segmentation,
                        }
                    
                    # Determine which prompt modes to run
                    if prompt_mode == 'ablation':
                        ablation_modes = ['init_only', 'init_scribble', 'init_point', 'init_scribble_point',
                                          'init_bbox', 'init_scribble_bbox', 'init_point_bbox', 'all']
                    else:
                        ablation_modes = [prompt_mode]
                    
                    # Run nnInteractive for each prompt mode
                    for mode in ablation_modes:
                        mode_pred = run_nninteractive_with_multiprompts(
                            query_image_path=query_path,
                            query_image_prompts=prompts_for_nninteractive,
                            device=device,
                            include_positives=include_positives,
                            include_negatives=include_negatives,
                            prompt_mode=mode,
                            prompt_order=args.prompt_order,
                        )
                        mode_key = f'nninteractive_{mode}'
                        outputs[mode_key] = mode_pred
                    
                    # For backward compat: also set the default key to the primary mode
                    primary_mode = ablation_modes[-1]  # last mode is the "main" one
                    outputs['nninteractive_pred_segmentation'] = outputs[f'nninteractive_{primary_mode}']
                    
                    ##### Step 4: Validation + Compute Dice ######
                    query_gt = outputs['query_gt'] # this is class-filtered
                    validation_results = validate_and_compute_dice(
                        outputs,
                        query_gt,
                        icl_threshold=0.55,
                        text_threshold=0.5,
                        regis_mean_threshold=0.5,
                        feat_sim_threshold=args.feat_sim_prob_dice_threshold,
                    )
                    
                    # Compute dice for ablation modes
                    query_shape = query_gt.shape
                    ablation_dice = {}
                    for mode in ablation_modes:
                        mode_key = f'nninteractive_{mode}'
                        if outputs[mode_key].shape == query_shape:
                            ablation_dice[mode_key] = compute_dice(
                                outputs[mode_key].astype(np.uint8), query_gt
                            )
                    validation_results['dice_scores'].update(ablation_dice)
                    
                    ##### Step 5: QC scoring for fused + nnInteractive #####
                    fused_mask = outputs['all_fused_initial_segmentation'].astype(np.uint8)
                    qc_scores['qc_fused'] = predict_qc_from_arrays(query_image, fused_mask, qc_model, device)
                    
                    nnint_mask = outputs['nninteractive_pred_segmentation'].astype(np.uint8)
                    qc_scores['qc_nninteractive'] = predict_qc_from_arrays(query_image, nnint_mask, qc_model, device)
                    
                    print(f"    QC fused={qc_scores['qc_fused']:.4f}, nninteractive={qc_scores['qc_nninteractive']:.4f}")
                    
                    support_names = [os.path.basename(sp) for sp in support_set]
                    result_entry = {
                        'query_name': query_name,
                        'support_names': support_names,
                        'query_idx': query_idx,
                        'sampling_idx': sampling_idx,
                        'class_label': class_idx,
                        'class_name': metadata['classes'][str(class_idx)],
                        'dice_scores': validation_results['dice_scores'],
                        'qc_scores': qc_scores,
                        'qc_gating': {
                            'enabled': not args.disable_qc,
                            'active_branches': active_names,
                            'filtered_branches': filtered_names,
                            'n_active': n_active,
                            'fused_uncertain_lo': fused_uncertain_lo,
                        },
                    }
                    all_results.append(result_entry)
                    
                    # save results to json file
                    with open(f'{eval_report_path}.json', 'w') as f:
                        json.dump(all_results, f, indent=4)
                    
                    # Print summary
                    print(f"    Shape validation: All passed: {all(validation_results['shape_validation'].values())}")
                    print(f"    Dice scores:")
                    for key, dice in validation_results['dice_scores'].items():
                        print(f"      {key}: {dice:.4f}")
                    
                except Exception as e:
                    print(f"    ERROR: {e}")
                    import traceback
                    traceback.print_exc()
            
        print()
        
    # save results to json file
    with open(f'{eval_report_path}.json', 'w') as f:
        json.dump(all_results, f, indent=4)
    
    # ===== QC-Guided Support Selection (inference-time strategy) =====
    # For each (query, class): adjudicate fused vs nnInteractive per sampling,
    # then pick the best sampling based on QC score.
    from collections import defaultdict as _dd
    qc_selected_results = []
    by_query_class = _dd(list)
    for e in all_results:
        key = (e['query_name'], e['class_label'])
        by_query_class[key].append(e)
    
    print("\n" + "="*80)
    print("QC-GUIDED SUPPORT SELECTION")
    print("="*80)
    
    qc_select_dice_agg = {class_idx: [] for class_idx in classes}
    
    for (qname, cls_label), entries in by_query_class.items():
        best_dice = -1
        best_entry = None
        for e in entries:
            qc_fused = e['qc_scores'].get('qc_fused', 0)
            qc_nn = e['qc_scores'].get('qc_nninteractive', 0)
            dice_fused = e['dice_scores'].get('all_fused_initial_segmentation', 0)
            dice_nn = e['dice_scores'].get('nninteractive_fused_best',
                       e['dice_scores'].get('nninteractive_pred_segmentation', 0))
            # Adjudicate: pick output with higher QC score
            if qc_fused > qc_nn:
                selected_dice = dice_fused
                selected_source = 'fused'
            else:
                selected_dice = dice_nn
                selected_source = 'nninteractive'
            # Track best across samplings (by QC confidence)
            qc_confidence = max(qc_fused, qc_nn)
            if qc_confidence > best_dice or best_entry is None:
                best_dice = qc_confidence
                best_entry = {**e, 'qc_selected_dice': selected_dice,
                              'qc_selected_source': selected_source}
        
        if best_entry is not None:
            qc_selected_results.append(best_entry)
            qc_select_dice_agg[cls_label].append(best_entry['qc_selected_dice'])
    
    # Print QC-selected summary
    for class_idx in classes:
        vals = qc_select_dice_agg[class_idx]
        if vals:
            cls_name = metadata['classes'][str(class_idx)]
            print(f"  {cls_name} (class {class_idx}): "
                  f"{np.mean(vals)*100:.1f} ± {np.std(vals)*100:.1f} (n={len(vals)})")
    
    overall_qc_selected = [d for v in qc_select_dice_agg.values() for d in v]
    if overall_qc_selected:
        print(f"  OVERALL: {np.mean(overall_qc_selected)*100:.1f}")
    
    # Save QC-selected results
    with open(f'{eval_report_path}_qc_selected.json', 'w') as f:
        json.dump(qc_selected_results, f, indent=4)
    print(f"  Saved: {eval_report_path}_qc_selected.json")
    print("="*80)
    
    # Print summary table
    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)
    
    # Aggregate Dice scores
    dice_agg = {class_idx: defaultdict(list) for class_idx in classes}
    qc_agg = {class_idx: defaultdict(list) for class_idx in classes}
    
    for result in all_results:
        class_idx = result['class_label']
        for key, dice in result['dice_scores'].items():
            dice_agg[class_idx][key].append(dice)
        if 'qc_scores' in result:
            for key, qc in result['qc_scores'].items():
                qc_agg[class_idx][key].append(qc)

    summary_keys = ['registration_fused_majority', 'icl', 'text_probabilities',
                    'feat_sim', 'all_fused_initial_segmentation', 'nninteractive_pred_segmentation']
    for class_idx in classes:
        print(f"For class {class_idx}:")
        print("-"*80)
        for key in summary_keys:
            vals = dice_agg[class_idx].get(key, [])
            if vals:
                print(f"  {key}: {np.mean(vals):.4f} ± {np.std(vals):.4f} (n={len(vals)})")
        for key in sorted(qc_agg[class_idx].keys()):
            vals = qc_agg[class_idx][key]
            if vals:
                print(f"  {key}: {np.mean(vals):.4f} ± {np.std(vals):.4f} (n={len(vals)})")
        print("="*80 + "\n")
    
    summary_table = pd.DataFrame({
        'class_name': [metadata['classes'][str(class_idx)] for class_idx in classes],
        **{key: [np.mean(dice_agg[class_idx].get(key, [0])) for class_idx in classes] for key in summary_keys},
    })
    summary_table.to_csv(f'{eval_report_path}.csv', index=False)