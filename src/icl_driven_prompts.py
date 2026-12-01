import warnings
warnings.filterwarnings('ignore')
import torch
import os
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional

from setup_paths import setup_paths
setup_paths(['ICL', 'Neuroverse3D'])

from weak_ICL.lightning_model import LightningModel # pyright: ignore[reportMissingImports]

def dense_incontextseg_prediction(query_image: np.ndarray, 
                                support_images: list[np.ndarray], 
                                support_segmentations: list[np.ndarray], 
                                resize_shape: Tuple[int, int, int] = (192, 192, 192),
                                icl_model: str = 'weak_ICL',
                                device: str = 'cuda') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''
    Perform dense in-context segmentation prediction using the Weak-ICL model. Follow InContextSeg/Weak-ICL/infer.ipynb for more details.
    Args:
        query_image: Query image (np.ndarray) in (D, H, W) format.
        support_images: List of support images (np.ndarray) in (D, H, W) format.
        support_segmentations: List of support segmentations (np.ndarray) in (D, H, W) format. Assumption: the segmentations are binary (i.e. already class-filtered)
        resize_shape: Resize shape for the query image and support images for ICL model to process. Default (192, 192, 192). May be modified when D << H.
        icl_model: ICL model to use: weak_ICL (default), neuroverse3D.
        device: Device to run on
    
    Returns:
        Segmentation probabilities (np.ndarray) predicted by the ICL model in (D, H, W) format.
        FG mask (np.ndarray) in (D, H, W) format.
        Uncertain mask (np.ndarray) in (D, H, W) format.
    '''
    
    if icl_model == 'weak_ICL': checkpoint_path = "/playpen-raid1/soumitri/InContextSeg/Weak-ICL/Checkpoints/weak_ICL_bbox.ckpt"
    elif icl_model == 'neuroverse3D': checkpoint_path = "/playpen-raid1/soumitri/InContextSeg/Neuroverse3D/checkpoint/neuroverse3D.ckpt"
    else: raise ValueError(f"Invalid ICL model: `{icl_model}` currently not supported!")
    
    model = LightningModel.load_from_checkpoint(checkpoint_path, map_location=device)
    model.eval()
    
    query_image_torch = F.interpolate(torch.from_numpy(query_image).float().unsqueeze(0).unsqueeze(0), size=resize_shape, mode='trilinear', align_corners=False)
    support_images_torch = torch.cat([F.interpolate(torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0), size=resize_shape, mode='trilinear', align_corners=False) for img in support_images], dim=0).unsqueeze(0)
    support_segmentations_torch = torch.cat([F.interpolate(torch.from_numpy(seg).float().unsqueeze(0).unsqueeze(0), size=resize_shape, mode='nearest') for seg in support_segmentations], dim=0).unsqueeze(0)
    
    # normalize target and context 
    target_in = model.normalize_3d_volume(query_image_torch)
    context_in = model.normalize_3d_volume(support_images_torch)
    dense_prompts = support_segmentations_torch
    
    with torch.no_grad():
        logits = model.forward_mask(target_in.to(device), context_in.to(device), dense_prompts.to(device))
    probabilities = torch.sigmoid(logits)
    
    # reshape to original shape
    probabilities = F.interpolate(
        probabilities, 
        size=query_image.shape, 
        mode='trilinear', 
        align_corners=False
    ).squeeze(0).squeeze(0).cpu().numpy()
    
    # also get fg and uncertain masks (threshold is 0.55 for FG and 0.51-0.55 for uncertain/negative)
    fg_mask = probabilities > 0.55
    uncertain_mask = (probabilities > 0.51) & (probabilities <= 0.55)
    
    return probabilities, fg_mask, uncertain_mask


#### TODO: add universeg, IRIS, etc. functions here




if __name__ == "__main__":
    query_root = "/playpen-raid1/soumitri/autoprompt3dmedseg/datasets_npz/BTCV"
    support_root = "/playpen-raid1/soumitri/autoprompt3dmedseg/datasets_npz/MSD_Spleen"
    query_ct, supports_ct = '0001.npz', ['spleen_2.npz']
    
    query_ct = np.load(os.path.join(query_root, query_ct), allow_pickle=True)
    query_ct_img, query_ct_gt = query_ct['imgs'], query_ct['gts']
    support_cts = [np.load(os.path.join(support_root, f), allow_pickle=True) for f in supports_ct]
    support_ct_imgs, support_ct_gts = [support_ct['imgs'] for support_ct in support_cts], [support_ct['gts'] for support_ct in support_cts]
    
    # label filtering
    query_label, support_label = 1, 1
    query_ct_gt = (query_ct_gt == query_label).astype(np.uint8)
    support_ct_gts = [(support_ct_gt == support_label).astype(np.uint8) for support_ct_gt in support_ct_gts]
    
    print("Query image shape:", query_ct_img.shape)
    print("Query GT shape:", query_ct_gt.shape)
    print("Support images shapes:", [img.shape for img in support_ct_imgs])
    print("Support GTs shapes:", [gt.shape for gt in support_ct_gts])
    
    resize_shape = (192, 192, 192)
    
    probabilities = dense_incontextseg_prediction(
        query_ct_img, support_ct_imgs, support_ct_gts, resize_shape
    )
    print("Segmentation probabilities shape:", probabilities.shape)
    
    def _compute_multi_class_dice(pred: np.ndarray, gt: np.ndarray) -> float:
        dice_scores = {}
        for class_id in range(1, pred.max() + 1):
            pred_binary, gt_binary = (pred == class_id).astype(np.float32), (gt == class_id).astype(np.float32)
            intersection, union = np.sum(pred_binary * gt_binary), np.sum(pred_binary) + np.sum(gt_binary)
            if union == 0: dice_scores[class_id] = 1.0 if intersection == 0 else 0.0
            dice_scores[class_id] = 2.0 * intersection / union
        return dice_scores
    
    dice = _compute_multi_class_dice((probabilities > 0.55).astype(np.uint8), query_ct_gt)
    print(f"Dice score: {dice}")