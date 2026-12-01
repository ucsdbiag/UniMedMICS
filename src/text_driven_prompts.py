# Setup paths to prioritize local source code
from setup_paths import setup_paths
setup_paths(['BiomedParseV2'])

# for this code to work, we need `conda activate biomedparse_v2`

import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import argparse
from typing import Tuple, List, Dict, Optional
import hydra # pyright: ignore[reportMissingImports]
from hydra import compose # pyright: ignore[reportMissingImports]
from hydra.core.global_hydra import GlobalHydra # pyright: ignore[reportMissingImports]
from utils import process_input, remove_padding # pyright: ignore[reportMissingImports]

# THIS IS FOR BIOMEDPARSEV2 MODEL ONLY (so far)
def run_inference_get_logits(model, imgs, text_prompts, device):
    """
    Run inference and return raw logits (before sigmoid/postprocessing).
    
    Returns:
        pred_gmasks_logits: [num_prompts, D, H, W] raw logits
        object_existence_logits: [num_prompts, D] raw logits
        pad_width, padded_size, valid_axis: for restoring original dimensions
    """
    ids = [int(_) for _ in text_prompts.keys() if _ != "instance_label"]
    ids.sort()
    text = "[SEP]".join([text_prompts[str(i)] for i in ids])
    
    imgs, pad_width, padded_size, valid_axis = process_input(imgs, 512)
    imgs = imgs.to(device).float()
    
    input_tensor = {
        "image": imgs.unsqueeze(0),  # (1, D, H, W)
        "text": [text],
    }

    with torch.no_grad():
        output = model(input_tensor, mode="eval", slice_batch_size=4)

    # Extract raw logits BEFORE sigmoid
    pred_gmasks_logits = output["predictions"]["pred_gmasks"]  # [num_prompts, D, H, W]
    object_existence_logits = output["predictions"]["object_existence"]  # [num_prompts, D]
    
    # Interpolate to 512x512 if needed (but keep as logits)
    if pred_gmasks_logits.shape[-2:] != (512, 512):
        num_prompts, D, H, W = pred_gmasks_logits.shape
        pred_gmasks_logits = pred_gmasks_logits.contiguous().reshape(num_prompts * D, 1, H, W)
        pred_gmasks_logits = F.interpolate(
            pred_gmasks_logits,
            size=(512, 512),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        pred_gmasks_logits = pred_gmasks_logits.squeeze(1).reshape(num_prompts, D, 512, 512)
    
    return pred_gmasks_logits, object_existence_logits, pad_width, padded_size, valid_axis, ids


def restore_original_shape(volume, pad_width, padded_size, valid_axis):
    """
    Restore volume to original shape after processing.
    This version preserves float values (for probabilities) instead of converting to int.
    """
    if pad_width is None or padded_size is None or valid_axis is None:
        return volume
    
    # Convert to torch tensor if numpy array
    if isinstance(volume, np.ndarray):
        volume_torch = torch.from_numpy(volume)
    else:
        volume_torch = volume
    
    # volume is [num_prompts, D, H, W] or [D, H, W]
    if len(volume_torch.shape) == 4:
        num_prompts, D, H, W = volume_torch.shape
        restored = []
        for p in range(num_prompts):
            restored_single = restore_single_volume_float(
                volume_torch[p], pad_width, padded_size, valid_axis
            )
            restored.append(restored_single)
        return np.stack(restored, axis=0)
    else:
        return restore_single_volume_float(volume_torch, pad_width, padded_size, valid_axis)


def restore_single_volume_float(vol, pad_width, padded_size, valid_axis):
    """
    Restore a single volume to original shape, preserving float values.
    This is a float-preserving version of process_output for probability maps.
    
    Args:
        vol: torch.Tensor [D, H, W] or [H, W]
        pad_width: padding information
        padded_size: original padded size
        valid_axis: original depth axis position
    
    Returns:
        restored: numpy array in original format
    """
    
    # Handle 2D case (single slice)
    if len(vol.shape) == 2:
        vol = vol.unsqueeze(0)  # [1, H, W]
    
    # Interpolate if needed (preserve float values)
    if vol.shape[-1] != padded_size or vol.shape[-2] != padded_size:
        # Need to interpolate from current size to padded_size
        vol = F.interpolate(
            vol.unsqueeze(0).float(), 
            size=(padded_size, padded_size), 
            mode="bilinear",  # Use bilinear for smoother probability interpolation
            align_corners=False,
            antialias=True,
        )
        vol = vol.squeeze(0).float()  # Keep as float, don't convert to int!
    else:
        vol = vol.float()  # Ensure float type
    
    # Convert to numpy and remove padding
    vol = vol.cpu().numpy()
    vol = remove_padding(vol, pad_width)
    
    # Move axis back to original position
    vol = np.moveaxis(vol, 0, valid_axis)
    
    return vol


#### MOST IMPORTANT FUNCTION FOR TEXT-DRIVEN PROMPTS ####
def extract_regions_from_probabilities(
    probabilities: np.ndarray,
    object_existence_probs: np.ndarray,
    fg_threshold: float = 0.7,
    uncertain_prob_range: Tuple[float, float] = (0.4, 0.7)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract FG and uncertain regions from probabilities.
    
    Args:
        probabilities: [D, H, W] sigmoid probabilities
        object_existence_probs: [D] sigmoid probabilities for object existence
        fg_threshold: Threshold for high-confidence FG (default: 0.7)
        uncertain_prob_range: (min, max) probability range for uncertainty regions
    
    Returns:
        fg_mask: [D, H, W] boolean mask for high-confidence foreground
        uncertain_mask: [D, H, W] boolean mask for uncertain regions
    """
    D, H, W = probabilities.shape
    
    # Filter by object existence (only consider slices where object exists)
    obj_exists = object_existence_probs > 0.5  # [D]
    
    fg_mask = np.zeros_like(probabilities, dtype=bool)
    uncertain_mask = np.zeros_like(probabilities, dtype=bool)
    
    # Collect probabilities from slices where object exists
    fg_probs_all = []
    for d in range(min(D, len(obj_exists))):
        if obj_exists[d]:
            slice_probs = probabilities[d]  # [H, W]
            fg_probs_all.append(slice_probs.flatten())
    
    if len(fg_probs_all) == 0:
        # No slices with object - return empty masks
        return fg_mask, uncertain_mask
        
    # fixed probability range for uncertainty regions
    uncertain_min = uncertain_prob_range[0]
    uncertain_max = uncertain_prob_range[1]
        
    # Apply thresholds to each slice
    for d in range(min(D, len(obj_exists))):
        slice_probs = probabilities[d]  # [H, W]
        
        if d < len(obj_exists) and obj_exists[d]:
            # High-confidence foreground: probabilities >= 95th percentile
            fg_mask[d] = slice_probs >= fg_threshold
            
            # Uncertain regions: between thresholds
            uncertain_mask[d] = (slice_probs >= uncertain_min) & (slice_probs <= uncertain_max)
    
    return fg_mask, uncertain_mask


def initialize_biomedparse_v2_model(device: str):
    # Initialize Hydra
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../BiomedParseV2/configs", job_name="prompt_generation")
    cfg = compose(config_name="model/biomedparse_3D")
    
    # Load model
    print("Loading BiomedParse model...")
    model = hydra.utils.instantiate(cfg, _convert_="object")['model']
    model.load_pretrained("/playpen-raid1/soumitri/autoprompt3dmedseg/BiomedParseV2/model_weights/biomedparse_v2.ckpt")
    model = model.to(device)
    model.eval()
    return model


def predict_ROI_from_biomedparse_v2(
    model, 
    query_image: np.ndarray,
    text_prompt: str,
    device: str,
    fg_threshold: float = 0.7,
    uncertain_prob_range: Tuple[float, float] = (0.4, 0.7),
):
    """Process a single volume and class to yield probabilities, foreground and uncertain regions."""
    
     # Keep original format - process_input will handle it
    imgs_for_processing = query_image.copy()  # Keep as numpy array
    
    # Create text prompt for this class
    text_prompts = {"1": text_prompt, "instance_label": 0}
    
    # Run inference
    pred_gmasks_logits, object_existence_logits, pad_width, padded_size, valid_axis, ids = \
        run_inference_get_logits(model, imgs_for_processing, text_prompts, device)
    
    # Apply sigmoid to get probabilities
    probabilities = torch.sigmoid(pred_gmasks_logits).cpu().numpy()  # [1, D, H, W]
    object_existence_probs = torch.sigmoid(object_existence_logits).cpu().numpy()  # [1, D]
    
    # Restore to original shape
    probabilities_orig = restore_original_shape(probabilities, pad_width, padded_size, valid_axis)  # [1, D, H, W]
    
    # object_existence_probs is already [1, D] numpy array - just extract
    object_existence_probs_1d = object_existence_probs[0]  # [D]
    
    # Extract to single class (remove batch dimension)
    probabilities_3d = probabilities_orig[0]  # Shape after process_output restoration
    
    # After process_output, volume is restored to ORIGINAL format
    # valid_axis tells us where D is in the original format:
    # - valid_axis=0: original was [D, H, W], restored is [D, H, W]
    # - valid_axis=2: original was [H, W, D], restored is [H, W, D]
    # - valid_axis=1: original was [H, D, W], restored is [H, D, W] (rare)
    
    # Convert to [D, H, W] format for processing (standardize to D-first)
    if valid_axis == 0:
        # Already in [D, H, W] format
        probabilities_3d_dhw = probabilities_3d
        D, H, W = probabilities_3d_dhw.shape
        print(f"  Probabilities shape after restoration: {probabilities_3d.shape} = [D, H, W] (valid_axis=0)")
    elif valid_axis == 2:
        # Need to transpose from [H, W, D] to [D, H, W]
        probabilities_3d_dhw = np.transpose(probabilities_3d, (2, 0, 1))  # [D, H, W]
        D, H, W = probabilities_3d_dhw.shape
        print(f"  Probabilities shape after restoration: {probabilities_3d.shape} = [H, W, D] -> transposed to [D, H, W] (valid_axis=2)")
    elif valid_axis == 1:
        # Need to transpose from [H, D, W] to [D, H, W]
        probabilities_3d_dhw = np.transpose(probabilities_3d, (1, 0, 2))  # [D, H, W]
        D, H, W = probabilities_3d_dhw.shape
        print(f"  Probabilities shape after restoration: {probabilities_3d.shape} = [H, D, W] -> transposed to [D, H, W] (valid_axis=1)")
    else:
        raise ValueError(f"Unexpected valid_axis: {valid_axis}. Expected 0, 1, or 2.")
    
    # Extract regions from probabilities (expects [D, H, W])
    fg_mask, uncertain_mask = extract_regions_from_probabilities(
        probabilities_3d_dhw,
        object_existence_probs_1d,
        fg_threshold=fg_threshold,
        uncertain_prob_range=uncertain_prob_range,
    )
    
    return probabilities_3d_dhw, fg_mask, uncertain_mask


# TODO: add functions for SAT or other text-driven models

if __name__ == "__main__":
    query_image_path = '/playpen-raid1/soumitri/autoprompt3dmedseg/datasets_npz/CHAOS_CT_Liver/1.npz'
    text_prompt = "liver"
    device = "cuda:0"
    fg_threshold = 0.7
    uncertain_prob_range = (0.4, 0.7)    
    query_image = np.load(query_image_path, allow_pickle=True)
    query_image_img, query_image_gt = query_image['imgs'], query_image['gts']
    print("Query image shape:", query_image_img.shape)
    print("Query GT shape:", query_image_gt.shape)
    
    # initialize model
    model = initialize_biomedparse_v2_model(device)
    
    probabilities_3d_dhw, fg_mask, uncertain_mask = predict_ROI_from_biomedparse_v2(
        model, query_image_img, text_prompt, device, fg_threshold, uncertain_prob_range
    )
    print("Probabilities shape:", probabilities_3d_dhw.shape)
    print("FG mask shape:", fg_mask.shape)
    print("Uncertain mask shape:", uncertain_mask.shape)