import numpy as np
import torch
import json
import matplotlib.pyplot as plt
import os


def compute_multiclass_dice(gt: np.ndarray, pred: np.ndarray):
    """Compute per-label Dice and mean Dice for non-zero labels in gt.

    Returns (per_label_dict, mean_dice, fg_dice)
    """
    gt = np.asarray(gt)
    pred = np.asarray(pred)
    if gt.shape != pred.shape:
        raise ValueError(f'GT shape {gt.shape} and pred shape {pred.shape} do not match')

    # Ensure integer label maps
    if not np.issubdtype(gt.dtype, np.integer):
        # if gt is float but contains integers, cast
        if np.all(np.mod(gt, 1) == 0):
            gt = gt.astype(np.int32)
        else:
            raise ValueError('GT must be integer label map for multiclass Dice')

    if not np.issubdtype(pred.dtype, np.integer):
        if np.all(np.mod(pred, 1) == 0):
            pred = pred.astype(np.int32)
        else:
            # if pred is probabilistic or binary float, threshold at 0.5
            pred = (pred > 0.5).astype(np.int32)

    labels = np.unique(gt)
    labels = labels[labels != 0]
    per_label = {}
    for lab in labels:
        gt_bin = (gt == lab)
        pred_bin = (pred == lab)
        inter = float(np.logical_and(gt_bin, pred_bin).sum())
        gt_sum = float(gt_bin.sum())
        pred_sum = float(pred_bin.sum())
        if gt_sum + pred_sum == 0:
            dice = 1.0
        else:
            dice = 2.0 * inter / (gt_sum + pred_sum)
        per_label[int(lab)] = float(dice)

    mean_dice = float(np.mean(list(per_label.values()))) if len(per_label) > 0 else 1.0

    # foreground (any label >0)
    gt_fg = (gt > 0)
    pred_fg = (pred > 0)
    inter_fg = float(np.logical_and(gt_fg, pred_fg).sum())
    gt_fg_sum = float(gt_fg.sum())
    pred_fg_sum = float(pred_fg.sum())
    if gt_fg_sum + pred_fg_sum == 0:
        fg_dice = 1.0
    else:
        fg_dice = 2.0 * inter_fg / (gt_fg_sum + pred_fg_sum)

    return per_label, mean_dice, float(fg_dice)


def visualize_segmentation_slice(image, initial_prediction, pred_segmentation, gt_mask, 
                                 slice_idx, output_path, alpha=0.5):
    """
    Visualize initial prediction, final prediction, and ground truth overlaid on image at a specific slice.
    
    Args:
        image: 3D or 4D numpy array (if 4D, first dimension will be squeezed to get 3D DHW format)
        initial_prediction: 3D numpy array (DHW format)
        pred_segmentation: 3D numpy array (DHW format)
        gt_mask: 3D numpy array (DHW format)
        slice_idx: int, slice index along depth dimension (D)
        output_path: str, path to save the visualization
        alpha: float, transparency for overlay (default 0.5)
    """
    # Handle 4D image by squeezing first dimension
    if image.ndim == 4:
        image = image.squeeze(0)  # (1, D, H, W) -> (D, H, W)
    
    # Ensure all arrays are 3D
    if image.ndim != 3 or initial_prediction.ndim != 3 or pred_segmentation.ndim != 3 or gt_mask.ndim != 3:
        raise ValueError(f"All arrays must be 3D after processing. Got shapes: image={image.shape}, "
                        f"initial_pred={initial_prediction.shape}, pred={pred_segmentation.shape}, gt={gt_mask.shape}")
    
    # Extract slice at bbox_slice_idx
    img_slice = image[slice_idx, :, :]
    initial_slice = initial_prediction[slice_idx, :, :]
    pred_slice = pred_segmentation[slice_idx, :, :]
    gt_slice = gt_mask[slice_idx, :, :]
    
    # Normalize image slice to 0-255 for visualization
    img_min, img_max = img_slice.min(), img_slice.max()
    if img_max > img_min:
        img_slice_norm = ((img_slice - img_min) / (img_max - img_min) * 255).astype(np.uint8)
    else:
        img_slice_norm = (img_slice * 255).astype(np.uint8) if img_max <= 1.0 else img_slice.astype(np.uint8)
    
    # Convert to RGB
    img_rgb = np.stack([img_slice_norm] * 3, axis=-1)
    
    # Use same color for all mask overlays
    mask_color = [255, 0, 0]  # Red color for all masks
    
    # Create colored mask function
    def create_colored_mask(mask, color):
        """Create a colored mask overlay."""
        colored = np.zeros_like(img_rgb)
        mask_binary = (mask > 0)
        colored[mask_binary] = color
        return colored
    
    # Create overlays with same color
    initial_colored = create_colored_mask(initial_slice, mask_color)
    pred_colored = create_colored_mask(pred_slice, mask_color)
    gt_colored = create_colored_mask(gt_slice, mask_color)
    
    # Create overlay function
    def overlay_mask(img, mask, alpha_val):
        """Overlay colored mask on image."""
        mask_binary = (mask.sum(axis=-1) > 0)
        overlay = img.copy().astype(np.float32)
        overlay[mask_binary] = overlay[mask_binary] * (1 - alpha_val) + mask[mask_binary].astype(np.float32) * alpha_val
        return overlay.astype(np.uint8)
    
    # Create overlays
    img_with_initial = overlay_mask(img_rgb, initial_colored, alpha)
    img_with_pred = overlay_mask(img_rgb, pred_colored, alpha)
    img_with_gt = overlay_mask(img_rgb, gt_colored, alpha)
    
    # Create figure with 1 row, 4 columns
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # Original image
    axes[0].imshow(img_slice_norm, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Initial prediction overlay
    axes[1].imshow(img_with_initial)
    axes[1].set_title('Initial Prediction')
    axes[1].axis('off')
    
    # Final prediction overlay
    axes[2].imshow(img_with_pred)
    axes[2].set_title('Final Prediction')
    axes[2].axis('off')
    
    # Ground truth overlay
    axes[3].imshow(img_with_gt)
    axes[3].set_title('Ground Truth')
    axes[3].axis('off')
    
    plt.suptitle(f'Slice {slice_idx} / {image.shape[0] - 1}', fontsize=14, y=0.98)
    plt.tight_layout()
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save visualization
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Visualization saved to {output_path}")