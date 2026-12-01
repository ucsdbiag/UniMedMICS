import numpy as np
import torch
import os
import torch.nn.functional as F
import itk
from typing import Tuple, Optional
import unigradicon
import icon_registration
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Note: Preprocessing is now done using unigradicon.preprocess() on ITK images
# This keeps things consistent with the unigradicon library

# ITK utilities #

def numpy_to_itk_image(arr: np.ndarray, 
                       spacing: Tuple[float, float, float],
                       origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                       direction: Optional[np.ndarray] = None) -> itk.Image:
    """
    Convert numpy array in (D, H, W) format to ITK image with metadata.
    
    Assumes input array is in (D, H, W) = (depth, height, width) = (z, y, x) format,
    and spacing is also in (D, H, W) order.
    
    ITK uses (x, y, z) order internally, so:
    - Array is transposed: (D, H, W) -> (W, H, D) for ITK
    - Spacing is converted: (spacing_D, spacing_H, spacing_W) -> (spacing_W, spacing_H, spacing_D)
    
    Args:
        arr: 3D numpy array in (D, H, W) format
        spacing: Physical spacing in mm in (D, H, W) order - e.g., from npz['spacing']
        origin: Physical origin (x, y, z) - defaults to (0, 0, 0)
        direction: Direction matrix (3x3) - defaults to identity
    
    Returns:
        ITK image with metadata set
    """
    # Convert spacing from (D, H, W) to ITK's (x, y, z) order
    # (D, H, W) = (z, y, x) -> ITK (x, y, z) = (W, H, D)
    # Reverse the spacing tuple: (spacing_D, spacing_H, spacing_W) -> (spacing_W, spacing_H, spacing_D)
    spacing_itk = tuple(float(s) for s in spacing[::-1])  # (x, y, z) = (W, H, D)
    
    # Transpose array from (D, H, W) to ITK's expected (W, H, D) order
    arr_itk_order = np.transpose(arr.astype(np.float32), (2, 1, 0))
    
    # Create ITK image
    itk_img = itk.image_from_array(arr_itk_order)
    
    # Set metadata
    itk_img.SetSpacing(spacing_itk)
    itk_img.SetOrigin(origin)
    
    if direction is not None:
        itk_img.SetDirection(itk.matrix_from_array(direction))
    else:
        # Identity direction matrix (default)
        direction_matrix = np.eye(3, dtype=np.float64)  # ITK expects float64 for direction
        itk_img.SetDirection(itk.matrix_from_array(direction_matrix))
    
    return itk_img


def itk_image_to_numpy(itk_img: itk.Image) -> np.ndarray:
    """
    Convert ITK image back to numpy array in (D, H, W) format.
    
    When we pass (D, H, W) arrays to ITK using transpose(2, 1, 0) -> (W, H, D),
    itk.array_from_image() returns them in (D, H, W) format directly.
    This matches the behavior in precompute_registration.py for DHW format.
    
    Args:
        itk_img: ITK image
    
    Returns:
        3D numpy array in (D, H, W) format
    """
    # Get array from ITK - for DHW format, it returns (D, H, W) directly
    # No transpose needed based on precompute_registration.py logic
    arr_dhw = itk.GetArrayFromImage(itk_img)
    
    return arr_dhw


# multi-atlas fusion strategies #

def majority_vote_fusion(one_hot_masks: list[np.ndarray]) -> np.ndarray:
    """
    Perform majority voting across a list of binary numpy masks.
    - Args:
        one_hot_masks: list of binary numpy arrays of shape (D,H,W)
    - Returns:
        numpy array mask of same shape as input masks (e.g., (D,H,W)), dtype: int
    """
    masks = np.stack(one_hot_masks, axis=0)  # (N, D, H, W)
    votes = np.sum(masks, axis=0)  # (D, H, W)
    majority = (votes >= (masks.shape[0] / 2)).astype(int)  # (D, H, W)
    return majority


def mean_probability_fusion(one_hot_masks: list[np.ndarray]) -> np.ndarray:
    """
    Perform mean probability fusion across a list of binary numpy masks.
    - Args:
        one_hot_masks: list of binary numpy arrays of shape (D,H,W)
    - Returns:
        numpy array mask of same shape as input masks (e.g., (D,H,W)), dtype: float
    """
    masks = np.stack(one_hot_masks, axis=0)  # (N, D, H, W)
    mean_prob = np.mean(masks, axis=0)  # (D, H, W)
    return mean_prob


def variance_of_atlas_outputs(one_hot_masks: list[np.ndarray]) -> np.ndarray:
    """
    Compute variance of atlas outputs fusion across a list of binary numpy masks.
    - Args:
        one_hot_masks: list of binary numpy arrays of shape (D,H,W)
    - Returns:
        numpy array mask of same shape as input masks (e.g., (D,H,W)), dtype: float
    """
    masks = np.stack(one_hot_masks, axis=0)  # (N, D, H, W)
    variance = np.var(masks, axis=0)  # (D, H, W)
    return variance


def entropy_of_atlas_outputs(one_hot_masks: list[np.ndarray]) -> np.ndarray:
    """
    Compute per-voxel predictive entropy from an ensemble of binary atlas masks.
    - We interpret the N binary atlas masks as N Bernoulli samples per voxel and
    estimate the foreground probability as:
        p(x) = (1/N) * Σ_i m_i(x),  with m_i(x) ∈ {0, 1}
    - Then the (natural-log) Bernoulli entropy is:
        H(x) = - p(x) log(p(x)) - (1 - p(x)) log(1 - p(x))
    - Args:
        one_hot_masks: list of binary numpy arrays of shape (D,H,W)
    - Returns:
        numpy array mask of same shape as input masks (e.g., (D,H,W)), dtype: float
    """
    masks = np.stack(one_hot_masks, axis=0).astype(np.float32)  # (N, D, H, W)
    p = masks.mean(axis=0)  # (D, H, W), in [0, 1]

    # Numerical stability: avoid log(0) and handle edge cases
    eps = 1e-8  # Use smaller epsilon for better stability
    # Replace any NaN or inf values with 0.5 (maximum entropy)
    p = np.nan_to_num(p, nan=0.5, posinf=0.5, neginf=0.5)
    # Clip to valid probability range
    p = np.clip(p, eps, 1.0 - eps)
    
    # Compute entropy with safe log operations
    # Both p and (1-p) are guaranteed to be in [eps, 1-eps] after clipping
    log_p, log_one_minus_p = np.log(p), np.log(1.0 - p)
    entropy = -(p * log_p + (1.0 - p) * log_one_minus_p)  # (D, H, W)
    return entropy


# registration model wrappers #

def register_with_icon(
    network_type: str,
    fixed_image: np.ndarray, 
    moving_image: np.ndarray,
    moving_segmentation: np.ndarray,
    fixed_modality: str,
    moving_modality: str,
    fixed_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    moving_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    fixed_origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    moving_origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    finetune_steps: Optional[int] = None,
    io_learning_rate: float = 8e-5
) -> np.ndarray:
    '''
    Register a pair of (fixed_image, moving_image) using unigradICON or multigradICON and warp moving segmentation.
    
    Here fixed_image is the query image and moving_image is the support image.
    The function warps the moving_segmentation to the fixed_image space, returning a pseudo-label
    for the query image that matches its shape.
    
    All inputs are expected to be numpy arrays in (D, H, W) format with spacing in (D, H, W) order.
    
    Args:
        network_type: 'unigradicon' or 'multigradicon' (TODO: add 'unicarl')
        fixed_image: Query image as numpy array in (D, H, W) format
        moving_image: Support image as numpy array in (D, H, W) format
        moving_segmentation: Support segmentation as numpy array in (D, H, W) format (uint8 or int labels)
        fixed_modality: 'ct' or 'mri' for fixed image
        moving_modality: 'ct' or 'mri' for moving image
        fixed_spacing: Physical spacing in mm in (D, H, W) order for fixed image. Default (1.0, 1.0, 1.0).
        moving_spacing: Physical spacing in mm in (D, H, W) order for moving image. Default (1.0, 1.0, 1.0).
        fixed_origin: Physical origin (x, y, z) for fixed image. Default (0,0,0).
        moving_origin: Physical origin (x, y, z) for moving image. Default (0,0,0).
        finetune_steps: Optional number of fine-tuning steps. Pass None for no fine-tuning.
    
    Returns:
        Warped segmentation as numpy array in (D, H, W) format matching fixed_image shape.
        This is the pseudo-label for the query (fixed) image.
    '''
    # Get the registration network
    if network_type == 'unigradicon':
        net = unigradicon.get_unigradicon()
    elif network_type == 'multigradicon':
        net = unigradicon.get_multigradicon()
    else:
        raise ValueError(f"Invalid network type: {network_type}")
        
    # Convert to ITK images with metadata (images should already be float32)
    fixed_itk = numpy_to_itk_image(fixed_image.astype(np.float32), fixed_spacing, fixed_origin)
    moving_itk = numpy_to_itk_image(moving_image.astype(np.float32), moving_spacing, moving_origin)
    
    # Preprocess using unigradicon's preprocessing (handles modality-specific normalization)
    fixed_itk = unigradicon.preprocess(fixed_itk, fixed_modality)
    moving_itk = unigradicon.preprocess(moving_itk, moving_modality)
    
    # Register using the ITK wrapper (handles everything internally)
    with torch.set_grad_enabled(finetune_steps is not None):
        phi_AB, phi_BA = icon_registration.itk_wrapper.register_pair(
            net,
            moving_itk,  # image_A (moving)
            fixed_itk,   # image_B (fixed)
            finetune_steps=finetune_steps,
            lr=io_learning_rate
        )
    
    # Convert moving segmentation to ITK image (uint8 for labels)
    moving_seg_itk = numpy_to_itk_image(
        moving_segmentation.astype(np.uint8), 
        moving_spacing, 
        moving_origin
    )
    
    # Cast segmentation to proper ITK type for resampling
    moving_seg_itk_uc = itk.CastImageFilter[type(moving_seg_itk), itk.Image[itk.UC, 3]].New()(moving_seg_itk)
    
    # Create nearest neighbor interpolator for segmentation (preserves discrete label values)
    interpolator = itk.NearestNeighborInterpolateImageFunction[itk.Image[itk.UC, 3], itk.D].New()
    interpolator.SetInputImage(moving_seg_itk_uc)
    
    # Create reference image from fixed_image to define output space (ensures matching shape)
    # Use a dummy uint8 array with same shape as fixed_image
    fixed_shape_dhw = fixed_image.shape  # (D, H, W)
    reference_seg_itk = numpy_to_itk_image(
        np.zeros(fixed_shape_dhw, dtype=np.uint8),
        fixed_spacing,
        fixed_origin
    )
    reference_seg_itk_uc = itk.CastImageFilter[type(reference_seg_itk), itk.Image[itk.UC, 3]].New()(reference_seg_itk)
    
    # Warp moving segmentation to fixed image space using phi_AB transform
    # use_reference_image=True ensures output matches fixed_image shape
    warped_seg_itk = itk.resample_image_filter(
        moving_seg_itk_uc,
        transform=phi_AB,
        interpolator=interpolator,
        use_reference_image=True,
        reference_image=reference_seg_itk_uc
    )
    
    # Convert warped segmentation back to numpy array in (D, H, W) format
    warped_seg_dhw = itk_image_to_numpy(warped_seg_itk)
    assert warped_seg_dhw.shape == fixed_image.shape, "Warped segmentation shape does not match fixed image shape"
    
    # also warp the moving image to the fixed image space
    #interpolator_img = itk.LinearInterpolateImageFunction.New(moving_itk)
    #warped_moving_itk = itk.resample_image_filter(
    #     moving_itk,
    #     transform=phi_AB,
    #     interpolator=interpolator_img,
    #     use_reference_image=True,
    #     reference_image=reference_seg_itk_uc
    # )
    # warped_moving_dhw = itk_image_to_numpy(warped_moving_itk)
    # assert warped_moving_dhw.shape == fixed_image.shape, "Warped moving image shape does not match fixed image shape"
    
    return warped_seg_dhw



def register_with_unicarl(fixed_image, moving_image, fixed_modality, moving_modality, io_steps=None):
    '''
    Register a pair of (fixed_image, moving_image) using unicarl. 
    Here fixed_image is the query image (np.ndarray) and moving_image is the support image (np.ndarray).
    '''
    # TODO: Implement unicarl registration
    raise NotImplementedError("unicarl registration not yet implemented")


def register_with_convex_adam(
    fixed_image: np.ndarray,
    moving_image: np.ndarray,
    moving_segmentation: np.ndarray,
    ckpt_path: str = 'anatomix/anatomix.pth',
    fixed_modality: str = 'ct',
    moving_modality: str = 'ct',
    lambda_weight: float = 0.75,
    grid_sp: int = 2,
    disp_hw: int = 1,
    io_steps: int = 80,
    selected_smooth: int = 0,
    grid_sp_adam: int = 2,
    ic: bool = True,
    fixed_minclip: Optional[float] = None,
    fixed_maxclip: Optional[float] = None,
    moving_minclip: Optional[float] = None,
    moving_maxclip: Optional[float] = None,
    downscale_feat_scalar: float = 0.1,
) -> np.ndarray:
    '''
    Register a pair of (fixed_image, moving_image) using Anatomix + ConvexAdam and warp moving segmentation.
    
    This function uses the anatomix feature extraction and ConvexAdam optimization from the anatomix codebase.
    It warps the moving_segmentation to the fixed_image space, returning a pseudo-label for the query image.
    
    All inputs are expected to be numpy arrays in (D, H, W) format. All arguments are directly taken from anatomix codebase.
    
    Args:
        fixed_image: Query image as numpy array in (D, H, W) format
        moving_image: Support image as numpy array in (D, H, W) format
        moving_segmentation: Support segmentation as numpy array in (D, H, W) format
        ckpt_path: Path to anatomix checkpoint file (e.g., 'anatomix/anatomix.pth')
        fixed_modality: 'ct' or 'mri' for fixed image (for clipping, defaults to 'ct' with [-450, 450])
        moving_modality: 'ct' or 'mri' for moving image
        lambda_weight: Diffusion reg weight during Adam instance optimization. Default 0.75.
        grid_sp: Grid spacing for the optimization grid. Default 2.
        disp_hw: Discretized search space width for MIND. Default 1.
        io_steps: Number of iterations for Adam instance optimization. Default 80.
        selected_smooth: Post-processing smoothing (usually not used). Default 0.
        grid_sp_adam: Grid spacing for Adam instance optimization. Default 2.
        ic: Enable inverse consistency. Default True.
        fixed_minclip: Minimum clipping value for fixed image. If None and fixed_modality='ct', uses -450.
        fixed_maxclip: Maximum clipping value for fixed image. If None and fixed_modality='ct', uses 450.
        moving_minclip: Minimum clipping value for moving image. Default None.
        moving_maxclip: Maximum clipping value for moving image. Default None.
        downscale_feat_scalar: Scale factor for network features. Default 0.1.
    
    Returns:
        Warped segmentation as numpy array in (D, H, W) format matching fixed_image shape.
        This is the pseudo-label for the query (fixed) image.
    '''
    import sys
    import os
    from pathlib import Path
    
    # Add anatomix model path to sys.path
    anatomix_base = Path(__file__).parent / 'anatomix'
    if anatomix_base.exists():
        sys.path.insert(0, str(anatomix_base / 'model'))
        sys.path.insert(0, str(anatomix_base / 'registration'))
    
    # Import anatomix modules
    try:
        from convex_adam_utils import extract_features, load_model  # pyright: ignore[reportMissingImports]
        from instance_optimization import run_stage1_registration, run_instance_opt, merge_features  # pyright: ignore[reportMissingImports]
    except ImportError as e:
        raise ImportError(
            f"Failed to import anatomix modules. Make sure anatomix directory exists at {anatomix_base}. "
            f"Error: {e}"
        )  # Set default clipping for CT if not provided
    if fixed_modality == 'ct' and fixed_minclip is None:
        fixed_minclip = -450
    if fixed_modality == 'ct' and fixed_maxclip is None:
        fixed_maxclip = 450
        fixed_minclip = -450
    if fixed_modality == 'ct' and fixed_maxclip is None:
        fixed_maxclip = 450
    
    # Use DHW order directly for torch (N, C, D, H, W)
    fixedim_dhw = fixed_image.astype(np.float32)
    movingim_dhw = moving_image.astype(np.float32)
    moving_seg_dhw = moving_segmentation.astype(np.float32)

    # Anatomix assumes fixed/moving volumes have the same shape.
    # If they differ (common in CHAOS/MSD), resample moving to fixed shape.
    if fixedim_dhw.shape != movingim_dhw.shape:
        target_shape = fixedim_dhw.shape
        movingim_dhw = F.interpolate(
            torch.from_numpy(movingim_dhw)[None, None].float(),
            size=target_shape,
            mode="trilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0).cpu().numpy()

        moving_seg_dhw = F.interpolate(
            torch.from_numpy(moving_seg_dhw)[None, None].float(),
            size=target_shape,
            mode="nearest",
        ).squeeze(0).squeeze(0).cpu().numpy()
    
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(ckpt_path)
    model = model.to(device)
    
    # Convert to torch tensors (anatomix expects (H, W, D) in numpy, then converts to torch)
    fixed_ch0 = torch.from_numpy(fixedim_dhw[np.newaxis, np.newaxis, ...]).float().to(device)
    moving_ch0 = torch.from_numpy(movingim_dhw[np.newaxis, np.newaxis, ...]).float().to(device)
    
    # Extract features using anatomix model
    pred_fixed, pred_moving = extract_features(
        fixedim_dhw,
        movingim_dhw,
        model,
        fixed_minclip,
        fixed_maxclip,
        moving_minclip,
        moving_maxclip,
    )
    
    # Downscale feature intensities
    pred_fixed = pred_fixed * downscale_feat_scalar
    pred_moving = pred_moving * downscale_feat_scalar
    
    # Merge with MIND features (no masks for now)
    mind_fixed, mind_moving, pred_fixed, pred_moving = merge_features(
        use_mask=False,
        pred_fixed=pred_fixed,
        pred_moving=pred_moving,
        mask_fixed=None,
        mask_moving=None,
        fixed_ch0=fixed_ch0,
        moving_ch0=moving_ch0,
    )
    
    D, H, W = pred_fixed.shape[-3:]  # torch format: (D, H, W)
    
    # Smooth features
    with torch.no_grad():
        features_fix, features_mov = pred_fixed, pred_moving
        features_fix_smooth = F.avg_pool3d(
            features_fix, grid_sp, stride=grid_sp,
        )
        features_mov_smooth = F.avg_pool3d(
            features_mov, grid_sp, stride=grid_sp,
        )
        n_ch = features_fix_smooth.shape[1]
    
    # Run coupled convex optimization (stage 1)
    disp_hr = run_stage1_registration(
        features_fix_smooth,
        features_mov_smooth,
        disp_hw,
        grid_sp,
        (D, H, W),
        n_ch,
        ic,
    )
    
    # Run Adam instance optimisation (stage 2)
    if io_steps > 0:
        disp_hr = run_instance_opt(
            disp_hr,
            features_fix,
            features_mov,
            grid_sp_adam,
            lambda_weight,
            (D, H, W),
            io_steps,
            selected_smooth,
            lr=1,
        )
    
    # Warp the segmentation with the estimated displacement
    # Create identity grid in (H, W, D) format
    grid1 = F.affine_grid(
        torch.eye(3, 4).unsqueeze(0).to(device),
        (1, 1, D, H, W),
        align_corners=False
    )
    
    # Normalize displacement field
    disp0 = disp_hr.float().permute(0, 2, 3, 4, 1)  # (B, C, H, W, D) -> (B, H, W, D, C)
    denom = torch.tensor([D - 1, H - 1, W - 1], device=device).view(1, 1, 1, 1, 3)
    disp0 = disp0 / denom * 2
    disp0 = disp0.flip(4)  # Flip last dimension for grid_sample
    
    # Warp segmentation using nearest neighbor interpolation
    moving_seg_tensor = torch.from_numpy(moving_seg_dhw[None, None, ...]).float().to(device)
    warped_seg = F.grid_sample(
        moving_seg_tensor,
        (grid1 + disp0),
        align_corners=False,
        mode='nearest',  # Use nearest neighbor for discrete labels
    )
    
    # Convert back to numpy and transpose from (H, W, D) to (D, H, W)
    warped_seg_dhw = warped_seg.squeeze().cpu().numpy()
    
    # Ensure output shape matches fixed_image
    assert warped_seg_dhw.shape == fixed_image.shape, \
        f"Warped segmentation shape {warped_seg_dhw.shape} does not match fixed image shape {fixed_image.shape}"
    
    return warped_seg_dhw



def register_with_ants(fixed_image, moving_image, io_steps):
    '''
    Register a pair of (fixed_image, moving_image) using ANTS. 
    Here fixed_image is the query image (np.ndarray) and moving_image is the support image (np.ndarray).
    '''
    # TODO: Implement ANTS registration
    raise NotImplementedError("ANTS registration not yet implemented")



if __name__ == "__main__":
    data_root = "/playpen-raid1/soumitri/autoprompt3dmedseg/datasets_npz"
    
    # for ff in [1]: #[1,2,5,6,8,16,18,21,22,23,24,26,27,28,29,30]:
    
    query = np.load(os.path.join(data_root, f'BTCV/0007.npz'), allow_pickle=True)
    supports = [np.load(os.path.join(data_root, f), allow_pickle=True) for f in ['CHAOS_T2/MR_CHAOS-T2_1_T2SPIR.npz', 'CHAOS_T2/MR_CHAOS-T2_5_T2SPIR.npz', 'CHAOS_T2/MR_CHAOS-T2_8_T2SPIR.npz', 'CHAOS_T2/MR_CHAOS-T2_8_T2SPIR.npz', 'CHAOS_T2/MR_CHAOS-T2_10_T2SPIR.npz']]
    
    query_img, query_gt, query_spacing = query['imgs'], query['gts'], query['spacing']
    support_imgs, support_gts, support_spacing = [support['imgs'] for support in supports], [support['gts'] for support in supports], [support['spacing'] for support in supports]
    
    # class filtering
    query_label, support_label = 1, 4
    query_gt = (query_gt == query_label).astype(np.uint8)
    support_gts = [(support_gt == support_label).astype(np.uint8) for support_gt in support_gts]
    
    registration_outputs = []
    for i in range(len(support_imgs)):
        warped_seg = register_with_icon(
            network_type='multigradicon',
            fixed_image=query_img,
            moving_image=support_imgs[i],
            moving_segmentation=support_gts[i],
            fixed_modality='ct',
            moving_modality='mri',
            fixed_spacing=query_spacing,
            moving_spacing=support_spacing[i],
            finetune_steps=75,
            io_learning_rate=8e-5
        )
        warped_seg_binary = (warped_seg > 0).astype(np.uint8)
        registration_outputs.append(warped_seg_binary)
    
    if len(registration_outputs) == 1: 
        multi_atlas_fused_prediction = registration_outputs[0]  
    else:
        multi_atlas_fused_prediction = majority_vote_fusion(registration_outputs)
    
    def _compute_multi_class_dice(pred: np.ndarray, gt: np.ndarray) -> float:
        dice_scores = {}
        for class_id in range(1, pred.max() + 1):
            pred_binary, gt_binary = (pred == class_id).astype(np.float32), (gt == class_id).astype(np.float32)
            intersection, union = np.sum(pred_binary * gt_binary), np.sum(pred_binary) + np.sum(gt_binary)
            if union == 0: dice_scores[class_id] = 1.0 if intersection == 0 else 0.0
            dice_scores[class_id] = 2.0 * intersection / union
        return dice_scores
    
    dice = _compute_multi_class_dice(multi_atlas_fused_prediction, query_gt)
    print(f"Dice score: {dice}")

    
    # # visualize the registration outputs
    # def _max_fg_slice(mask_dhw):
    #     m = (mask_dhw > 0).astype(np.float32)
    #     if m.sum() == 0:
    #         return mask_dhw.shape[0] // 2
    #     return int(np.argmax(m.sum(axis=(1, 2))))

    # n_supp = len(support_imgs)
    # s_query = _max_fg_slice(query_gt)
    # s_supp = [_max_fg_slice(support_gts[i]) for i in range(n_supp)]

    # n_cols = max(1, 1 + n_supp)
    # fig, axes = plt.subplots(3, n_cols, figsize=(3 * n_cols, 12), squeeze=False)

    # def _overlay_mask(ax, img, mask_2d, alpha=0.5):
    #     ax.imshow(img, cmap='gray')
    #     if mask_2d.sum() > 0:
    #         ov = np.zeros((*mask_2d.shape, 4))
    #         ov[:, :, 0] = mask_2d.astype(float)
    #         ov[:, :, 2] = mask_2d.astype(float) * 0.8
    #         ov[:, :, 3] = mask_2d.astype(float) * alpha
    #         ax.imshow(ov)
    #     ax.axis('off')

    # q_slice_img = query_img[s_query]
    
    # # Row 0: original image slices (query, then supports at respective max-FG slices)
    # axes[0, 0].imshow(q_slice_img, cmap='gray')
    # axes[0, 0].set_title('Query')
    # axes[0, 0].axis('off')
    # for i in range(n_supp):
    #     axes[0, 1 + i].imshow(support_imgs[i][s_supp[i]], cmap='gray')
    #     axes[0, 1 + i].set_title(f'Support {i+1}')
    #     axes[0, 1 + i].axis('off')


    # # Row 1: warped support images at query slice
    # axes[2, 0].imshow(q_slice_img, cmap='gray')
    # axes[2, 0].set_title('Query')
    # axes[2, 0].axis('off')
    # for i in range(n_supp):
    #     warped_support_slice = warped_support_imgs[i][s_query] if len(warped_support_imgs) > i else q_slice_img
    #     axes[2, 1 + i].imshow(warped_support_slice, cmap='gray')
    #     axes[2, 1 + i].set_title(f'Warped Support {i+1}')
    #     axes[2, 1 + i].axis('off')

    # # Row 2: query GT on warped support image slice; support GTs on original support images at respective slices
    # warped_support_slice = warped_support_imgs[0][s_query] if len(warped_support_imgs) > 0 else q_slice_img
    # _overlay_mask(axes[2, 0], warped_support_slice, (query_gt[s_query] > 0).astype(float))
    # axes[2, 0].set_title('Query GT (on warped support)')
    # for i in range(n_supp):
    #     sup_slice = support_imgs[i][s_supp[i]]  # Original support image
    #     gt_slice = (support_gts[i][s_supp[i]] > 0).astype(float)
    #     _overlay_mask(axes[2, 1 + i], sup_slice, gt_slice)
    #     axes[2, 1 + i].set_title(f'Support {i+1} GT')

    # plt.tight_layout()
    # out_path = os.path.join('visualizations/registration', 'ct_liver_1_multi_atlas.png')
    # plt.savefig(out_path, dpi=150, bbox_inches='tight')
    # plt.close()
    # print(f"Saved registration viz to {out_path}")
