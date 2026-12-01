import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from typing import Tuple, List, Dict, Optional
from scipy.ndimage import distance_transform_edt
from scipy.spatial import Voronoi
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from scipy.ndimage import binary_erosion, binary_dilation, distance_transform_edt
import warnings
warnings.filterwarnings("ignore")


# Note: these functions are kind of specific to BiomedParseV2 (although might just work with other methods as well)
# We will add more functions that are generic to ICL or atlas-based methods.

def get_slice_with_maximal_foreground(fg_mask: np.ndarray, axis: int = 0) -> int:
    """
    Find the slice with the most foreground voxels along a given axis.
    
    Args:
        fg_mask: 3D binary mask [D, H, W]
        axis: Axis along which to find the slice (0=axial/D, 1=coronal/H, 2=sagittal/W)
    
    Returns:
        Index of the slice with maximum foreground
    """
    # Sum over the other two axes
    if axis == 0:
        fg_per_slice = fg_mask.sum(axis=(1, 2))  # [D]
    elif axis == 1:
        fg_per_slice = fg_mask.sum(axis=(0, 2))  # [H]
    elif axis == 2:
        fg_per_slice = fg_mask.sum(axis=(0, 1))  # [W]
    else:
        raise ValueError(f"axis must be 0, 1, or 2, got {axis}")
    
    return int(np.argmax(fg_per_slice))


def get_slice_with_maximal_foreground_multiview(fg_mask: np.ndarray) -> Dict[str, int]:
    """
    Find the slice with the most foreground voxels for all three views.
    
    Args:
        fg_mask: 3D binary mask [D, H, W]
    
    Returns:
        Dictionary with keys 'axial', 'coronal', 'sagittal' containing slice indices
    """
    return {
        'axial': get_slice_with_maximal_foreground(fg_mask, axis=0),      # D axis -> H×W slice
        'coronal': get_slice_with_maximal_foreground(fg_mask, axis=1),    # H axis -> D×W slice
        'sagittal': get_slice_with_maximal_foreground(fg_mask, axis=2),   # W axis -> D×H slice
    }


def get_2d_slice_and_coords(
    volume: np.ndarray,
    slice_idx: int,
    view: str
) -> Tuple[np.ndarray, callable]:
    """
    Extract a 2D slice from a 3D volume and return a function to convert 2D coords to 3D.
    
    Args:
        volume: 3D array [D, H, W]
        slice_idx: Index along the view's axis
        view: One of 'axial', 'coronal', 'sagittal'
    
    Returns:
        slice_2d: 2D array
        coord_to_3d: Function that converts (row, col) to (d, h, w) coordinates
    """
    if view == 'axial':
        # Slice along D axis -> shape [H, W], row=H, col=W
        slice_2d = volume[slice_idx, :, :]
        def coord_to_3d(row, col):
            return (slice_idx, row, col)  # (D, H, W)
    elif view == 'coronal':
        # Slice along H axis -> shape [D, W], row=D, col=W
        slice_2d = volume[:, slice_idx, :]
        def coord_to_3d(row, col):
            return (row, slice_idx, col)  # (D, H, W)
    elif view == 'sagittal':
        # Slice along W axis -> shape [D, H], row=D, col=H
        slice_2d = volume[:, :, slice_idx]
        def coord_to_3d(row, col):
            return (row, col, slice_idx)  # (D, H, W)
    else:
        raise ValueError(f"view must be 'axial', 'coronal', or 'sagittal', got {view}")
    
    return slice_2d, coord_to_3d


def create_disk_structuring_element(radius: int) -> np.ndarray:
    """
    Create a circular (disk) structuring element for morphological operations.
    
    Args:
        radius: Radius of the disk in pixels
    
    Returns:
        Binary array [2*radius+1, 2*radius+1] with disk shape
    """
    size = 2 * radius + 1
    center = radius
    y, x = np.ogrid[:size, :size]
    dist_from_center = np.sqrt((x - center)**2 + (y - center)**2)
    disk = dist_from_center <= radius
    return disk.astype(bool)


def compute_mask_thickness(mask_2d: np.ndarray) -> float:
    """
    Compute average thickness of a 2D binary mask.
    Uses distance transform from boundary to estimate thickness.
    
    Args:
        mask_2d: Binary mask [H, W]
    
    Returns:
        Average thickness (pixels)
    """
    if mask_2d.sum() == 0:
        return 0.0
    
    # Compute distance transform from boundary
    # For interior points, this gives distance to nearest boundary
    dist_transform = distance_transform_edt(mask_2d)
    
    # Average thickness is mean of distance transform (only for interior points)
    # We consider points that are at least 1 pixel from boundary as "interior"
    interior_mask = dist_transform > 0
    if interior_mask.sum() == 0:
        return 1.0  # Very thin mask
    
    avg_thickness = dist_transform[interior_mask].mean()
    return float(avg_thickness)


def construct_scribbles(
    fg_mask: np.ndarray,
    uncertain_mask: np.ndarray,
    slice_idx: int,
    radius: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct both positive and negative scribbles from foreground and uncertain masks.
    
    For positive scribbles: erodes the foreground mask to ensure we're in the core region.
    For negative scribbles: dilates the uncertain mask, then removes both the original 
    uncertain mask and foreground mask (creating a cavity/boundary region) to ensure 
    we're in true negative space that doesn't encroach on foreground.
    
    Args:
        fg_mask: 3D foreground mask [D, H, W]
        uncertain_mask: 3D uncertain mask [D, H, W]
        slice_idx: Slice index to process
        radius: Morphological operation radius. If None, computed from mask thickness or defaults to 2.
    
    Returns:
        pos_scribble: 3D binary mask [D, H, W] with positive scribble at slice_idx
        neg_scribble: 3D binary mask [D, H, W] with negative scribble at slice_idx
    """
    pos_scribble = np.zeros_like(fg_mask, dtype=np.uint8)
    neg_scribble = np.zeros_like(uncertain_mask, dtype=np.uint8)
    
    fg_mask_2d = fg_mask[slice_idx].astype(bool)  # [H, W]
    uncertain_mask_2d = uncertain_mask[slice_idx].astype(bool)  # [H, W]
    
    # Determine radius from foreground mask thickness
    if radius is None:
        if fg_mask_2d.sum() > 0:
            # Compute from foreground mask thickness
            avg_thickness = compute_mask_thickness(fg_mask_2d)
            radius = max(1, min(int(avg_thickness * 0.3), 5))  # 30% of thickness, clamped to [1, 5]
            if radius < 2:
                radius = 2  # Default minimum of 2
        else:
            radius = 2  # Default if no foreground
    
    # Create circular (disk) structuring element for isotropic morphological operations
    struct_element = create_disk_structuring_element(radius)
    
    # Construct positive scribble: erode foreground to get core region
    if fg_mask_2d.sum() > 0:
        pos_mask_2d = binary_erosion(fg_mask_2d, structure=struct_element)
        pos_scribble[slice_idx] = pos_mask_2d.astype(np.uint8)
    
    # Construct negative scribble: dilate uncertain, then subtract uncertain and foreground
    if uncertain_mask_2d.sum() > 0:
        # Dilate the uncertain mask
        dilated_uncertain = binary_dilation(uncertain_mask_2d, structure=struct_element)
        
        # Create cavity: dilated uncertain minus original uncertain minus foreground
        # This ensures we're in true negative space, not encroaching on foreground
        neg_mask_2d = dilated_uncertain & (~uncertain_mask_2d) & (~fg_mask_2d)
        neg_scribble[slice_idx] = neg_mask_2d.astype(np.uint8)
    
    return pos_scribble, neg_scribble


def construct_bounding_box_from_fg(
    fg_mask_2d: np.ndarray,
    uncertain_mask_2d: np.ndarray,
    padding: int = 5,
    min_size: int = 64,
    max_size: int = 192
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Construct adaptive bounding box from binary FG (and UC) regions."""
    H, W = fg_mask_2d.shape
    
    fg_coords = np.where(fg_mask_2d)
    
    if len(fg_coords[0]) == 0:
        center_h, center_w = H // 2, W // 2
        size = min(min_size * 2, H, W) // 2
        h1 = max(0, center_h - size)
        h2 = min(H, center_h + size)
        w1 = max(0, center_w - size)
        w2 = min(W, center_w + size)
        return (h1, h2), (w1, w2)
    
    # fg_coverage = len(fg_coords[0]) / (H * W)
    # if fg_coverage > 0.5:
    #     h_coords = fg_coords[0]
    #     w_coords = fg_coords[1]
    #     h_10th, h_90th = np.percentile(h_coords, [10, 90])
    #     w_10th, w_90th = np.percentile(w_coords, [10, 90])
    #     h_min, h_max = int(h_10th), int(h_90th)
    #     w_min, w_max = int(w_10th), int(w_90th)
    # else:
    
    h_min, h_max = fg_coords[0].min(), fg_coords[0].max()
    w_min, w_max = fg_coords[1].min(), fg_coords[1].max()
    
    h1 = max(0, h_min - padding)
    h2 = min(H, h_max + padding + 1)
    w1 = max(0, w_min - padding)
    w2 = min(W, w_max + padding + 1)
    
    current_h = h2 - h1
    current_w = w2 - w1
    
    # Compute mean FG coordinate for centering when needed
    fg_mean_h = fg_coords[0].mean()
    fg_mean_w = fg_coords[1].mean()
    
    if current_h < min_size:
        center_h = (h1 + h2) // 2
        h1 = max(0, center_h - min_size // 2)
        h2 = min(H, h1 + min_size)
    
    if current_w < min_size:
        center_w = (w1 + w2) // 2
        w1 = max(0, center_w - min_size // 2)
        w2 = min(W, w1 + min_size)
    
    if h2 - h1 > max_size:
        # Center around mean FG coordinate
        center_h = int(fg_mean_h)
        h1 = center_h - max_size // 2
        h2 = h1 + max_size
        h1 = max(0, h1)
        h2 = min(H, h2)
        # Adjust if we hit boundaries
        if h2 - h1 < max_size:
            if h1 == 0:
                h2 = max_size
            elif h2 == H:
                h1 = H - max_size
    
    if w2 - w1 > max_size:
        # Center around mean FG coordinate
        center_w = int(fg_mean_w)
        w1 = center_w - max_size // 2
        w2 = w1 + max_size
        w1 = max(0, w1)
        w2 = min(W, w2)
        # Adjust if we hit boundaries
        if w2 - w1 < max_size:
            if w1 == 0:
                w2 = max_size
            elif w2 == W:
                w1 = W - max_size
    
    return (h1, h2), (w1, w2)


def construct_bounding_box_multiview(
    fg_mask: np.ndarray,
    uncertain_mask: np.ndarray,
    slice_indices: Dict[str, int],
    padding: int = 5,
    min_size: int = 64,
    max_size: int = 192
) -> Dict[str, Dict]:
    """
    Construct adaptive bounding boxes from all three views.
    
    Args:
        fg_mask: 3D foreground mask [D, H, W]
        uncertain_mask: 3D uncertain mask [D, H, W]
        slice_indices: Dict with 'axial', 'coronal', 'sagittal' slice indices
        padding: Extra margin around the tight bounding box
        min_size: Minimum allowed dimension for the box
        max_size: Maximum allowed dimension for the box
    
    Returns:
        Dictionary with keys 'axial', 'coronal', 'sagittal', each containing:
            - 'bbox_2d': ((row1, row2), (col1, col2)) in 2D slice coordinates
            - 'bbox_3d': [[d1, d2], [h1, h2], [w1, w2]] in 3D volume coordinates
            - 'slice_idx': The slice index for this view
            - 'fg_mask_2d': 2D FG mask at this slice
            - 'uncertain_mask_2d': 2D uncertain mask at this slice
    """
    results = {}
    
    for view in ['axial', 'coronal', 'sagittal']:
        slice_idx = slice_indices[view]
        
        # Get 2D slices
        fg_2d, coord_to_3d = get_2d_slice_and_coords(fg_mask, slice_idx, view)
        uc_2d, _ = get_2d_slice_and_coords(uncertain_mask, slice_idx, view)
        
        # Construct 2D bounding box
        bbox_2d = construct_bounding_box_from_fg(
            fg_2d.astype(bool), uc_2d.astype(bool),
            padding=padding, min_size=min_size, max_size=max_size
        )
        (row1, row2), (col1, col2) = bbox_2d
        
        # Convert 2D bbox corners to 3D coordinates
        corner1_3d = coord_to_3d(row1, col1)  # (d, h, w)
        corner2_3d = coord_to_3d(row2, col2)  # (d, h, w)
        
        # Build 3D bbox in [[d1, d2], [h1, h2], [w1, w2]] format
        # For the axis we're slicing along, the range is [slice_idx, slice_idx+1]
        if view == 'axial':
            bbox_3d = [[slice_idx, slice_idx + 1], [row1, row2], [col1, col2]]
        elif view == 'coronal':
            bbox_3d = [[row1, row2], [slice_idx, slice_idx + 1], [col1, col2]]
        elif view == 'sagittal':
            bbox_3d = [[row1, row2], [col1, col2], [slice_idx, slice_idx + 1]]
        
        results[view] = {
            'bbox_2d': bbox_2d,
            'bbox_3d': bbox_3d,
            'slice_idx': slice_idx,
            'fg_mask_2d': fg_2d,
            'uncertain_mask_2d': uc_2d,
        }
    
    return results


def construct_tight_3d_bbox_from_views(
    view_bboxes: Dict[str, Dict],
    fg_mask: np.ndarray
) -> List[List[int]]:
    """
    Construct a tight 3D bounding box by combining information from all views.
    
    This creates a single 3D bbox that encompasses the foreground region,
    using the bounds from each view to define the extents along each axis.
    
    Args:
        view_bboxes: Output from construct_bounding_box_multiview()
        fg_mask: 3D foreground mask [D, H, W] for fallback
    
    Returns:
        bbox_3d: [[d1, d2], [h1, h2], [w1, w2]]
    """
    D, H, W = fg_mask.shape
    
    # From axial view (slice along D), we get H and W bounds
    axial_bbox = view_bboxes['axial']['bbox_2d']
    h_from_axial = axial_bbox[0]  # (h1, h2)
    w_from_axial = axial_bbox[1]  # (w1, w2)
    
    # From coronal view (slice along H), we get D and W bounds
    coronal_bbox = view_bboxes['coronal']['bbox_2d']
    d_from_coronal = coronal_bbox[0]  # (d1, d2)
    w_from_coronal = coronal_bbox[1]  # (w1, w2)
    
    # From sagittal view (slice along W), we get D and H bounds
    sagittal_bbox = view_bboxes['sagittal']['bbox_2d']
    d_from_sagittal = sagittal_bbox[0]  # (d1, d2)
    h_from_sagittal = sagittal_bbox[1]  # (h1, h2)
    
    # Combine: take intersection (tighter) or union (looser) of bounds
    # Using union to ensure we don't miss any foreground
    d1 = min(d_from_coronal[0], d_from_sagittal[0])
    d2 = max(d_from_coronal[1], d_from_sagittal[1])
    h1 = min(h_from_axial[0], h_from_sagittal[0])
    h2 = max(h_from_axial[1], h_from_sagittal[1])
    w1 = min(w_from_axial[0], w_from_coronal[0])
    w2 = max(w_from_axial[1], w_from_coronal[1])
    
    # Clamp to volume bounds
    d1, d2 = max(0, d1), min(D, d2)
    h1, h2 = max(0, h1), min(H, h2)
    w1, w2 = max(0, w1), min(W, w2)
    
    return [[d1, d2], [h1, h2], [w1, w2]]


def sample_points_farthest_point_sampling(
    fg_coords: Tuple[np.ndarray, np.ndarray],
    fg_probs: np.ndarray,
    num_points: int,
    bbox: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
) -> np.ndarray:
    """
    Sample points using Farthest Point Sampling (FPS) for spatial diversity.
    Incorporates centrality and boundary avoidance.
    
    Args:
        fg_coords: Tuple of (h_coords, w_coords) arrays
        fg_probs: Probabilities at those coordinates
        num_points: Number of points to sample
        bbox: Optional bounding box ((h1, h2), (w1, w2)) for boundary avoidance
    
    Returns:
        points: Array of shape [num_points, 2] with [h, w] coordinates
    """
    h_coords, w_coords = fg_coords
    num_available = len(h_coords)
    
    if num_available <= num_points:
        return np.stack([h_coords, w_coords], axis=1)
    
    # Filter out points too close to bbox edges (stronger filtering)
    if bbox is not None:
        (h1, h2), (w1, w2) = bbox
        edge_margin = max(15, min((h2 - h1), (w2 - w1)) // 6)  # At least 15px or ~17% from edge
        away_from_edge = (
            (h_coords >= h1 + edge_margin) & (h_coords <= h2 - edge_margin) &
            (w_coords >= w1 + edge_margin) & (w_coords <= w2 - edge_margin)
        )
        if away_from_edge.sum() >= num_points:
            h_coords = h_coords[away_from_edge]
            w_coords = w_coords[away_from_edge]
            fg_probs = fg_probs[away_from_edge]
            num_available = len(h_coords)
            coords = np.stack([h_coords, w_coords], axis=1)
        else:
            # Relax constraint if too few points
            edge_margin = max(8, min((h2 - h1), (w2 - w1)) // 10)
            away_from_edge = (
                (h_coords >= h1 + edge_margin) & (h_coords <= h2 - edge_margin) &
                (w_coords >= w1 + edge_margin) & (w_coords <= w2 - edge_margin)
            )
            if away_from_edge.sum() >= num_points:
                h_coords = h_coords[away_from_edge]
                w_coords = w_coords[away_from_edge]
                fg_probs = fg_probs[away_from_edge]
                num_available = len(h_coords)
                coords = np.stack([h_coords, w_coords], axis=1)
    
    if num_available <= num_points:
        return np.stack([h_coords, w_coords], axis=1)
    
    # Stack coordinates for distance computation
    if 'coords' not in locals():
        coords = np.stack([h_coords, w_coords], axis=1)  # [N, 2]
    
    # Compute centrality and boundary scores
    fg_center = (h_coords.mean(), w_coords.mean())
    distances_from_center = np.sqrt((h_coords - fg_center[0])**2 + (w_coords - fg_center[1])**2)
    max_dist = distances_from_center.max()
    centrality = 1.0 - (distances_from_center / max_dist) if max_dist > 0 else np.ones_like(distances_from_center)
    
    # Boundary penalty: stronger penalty for points near edges
    if bbox is not None:
        (h1, h2), (w1, w2) = bbox
        edge_margin = min((h2 - h1), (w2 - w1)) // 6
        dist_from_edge_h = np.minimum(h_coords - h1, h2 - h_coords)
        dist_from_edge_w = np.minimum(w_coords - w1, w2 - w_coords)
        dist_from_edge = np.minimum(dist_from_edge_h, dist_from_edge_w)
        # Strong penalty: points within margin get very low score
        boundary_score = np.clip(dist_from_edge / max(edge_margin, 1), 0, 1)
        boundary_score = boundary_score ** 2  # Quadratic penalty for stronger effect
    else:
        boundary_score = np.ones_like(centrality)
    
    # Start with point that balances probability, centrality, and boundary
    combined_score = fg_probs * 0.3 + centrality * 0.2 + boundary_score * 0.5 # hyperparameters!!!
    selected_indices = [np.argmax(combined_score)]
    remaining_indices = set(range(num_available)) - {selected_indices[0]}
    
    # Compute minimum required distance between points (based on bbox size)
    if bbox is not None:
        (h1, h2), (w1, w2) = bbox
        min_distance = min((h2 - h1), (w2 - w1)) // (num_points + 1)  # Ensure good spacing
    else:
        min_distance = 0
    
    # Iteratively add points using hybrid scoring
    while len(selected_indices) < num_points and len(remaining_indices) > 0:
        selected_coords = coords[selected_indices]  # [M, 2]
        remaining_coords = coords[list(remaining_indices)]  # [R, 2]
        remaining_idx_list = list(remaining_indices)
        
        # Spatial diversity: minimum distance to selected points
        distances = cdist(remaining_coords, selected_coords)  # [R, M]
        min_distances = distances.min(axis=1)  # [R]
        
        # Filter out points too close to already selected points
        if min_distance > 0:
            far_enough = min_distances >= min_distance
            if far_enough.sum() > 0:
                remaining_coords = remaining_coords[far_enough]
                remaining_idx_list = [remaining_idx_list[i] for i in np.where(far_enough)[0]]
                min_distances = min_distances[far_enough]
        
        if len(remaining_idx_list) == 0:
            # No points far enough - relax constraint
            min_distance = min_distance * 0.7
            continue
        
        # Normalize spatial score (higher is better - farther from selected)
        spatial_score = min_distances / (min_distances.max() + 1e-6)
        
        # Get scores for remaining points
        remaining_centrality = centrality[remaining_idx_list]
        remaining_boundary = boundary_score[remaining_idx_list]
        
        # Hybrid score: prioritize spatial diversity strongly
        # Alternate between preferring central and peripheral to ensure mix
        num_selected = len(selected_indices)
        if num_selected % 2 == 0:
            # Prefer more central points
            centrality_weight = 0.15
        else:
            # Prefer more peripheral points
            centrality_weight = -0.1  # Negative to prefer lower centrality
        
        hybrid_score = (
            spatial_score * 0.75 +  # Spatial diversity (most important - increased from 0.5)
            remaining_centrality * centrality_weight +  # Centrality mix
            remaining_boundary * 0.2  # Boundary avoidance
        )
        
        # Select point with highest hybrid score
        best_idx_in_remaining = np.argmax(hybrid_score)
        best_global_idx = remaining_idx_list[best_idx_in_remaining]
        
        selected_indices.append(best_global_idx)
        remaining_indices.remove(best_global_idx)
    
    # Convert to array format
    points = coords[selected_indices]  # [num_points, 2]
    return points


def sample_points_kmeans_clustering(
    fg_coords: Tuple[np.ndarray, np.ndarray],
    fg_probs: np.ndarray,
    num_points: int,
    bbox: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
) -> np.ndarray:
    """
    Sample points using K-means clustering for spatial diversity.
    Selects the highest probability point from each cluster.
    
    Args:
        fg_coords: Tuple of (h_coords, w_coords) arrays
        fg_probs: Probabilities at those coordinates
        num_points: Number of points to sample (number of clusters)
        bbox: Optional bounding box for boundary filtering
    
    Returns:
        points: Array of shape [num_points, 2] with [h, w] coordinates
    """
    h_coords, w_coords = fg_coords
    num_available = len(h_coords)
    
    if num_available <= num_points:
        return np.stack([h_coords, w_coords], axis=1)
    
    # Filter out edge points if bbox provided (stronger filtering)
    if bbox is not None:
        (h1, h2), (w1, w2) = bbox
        edge_margin = max(15, min((h2 - h1), (w2 - w1)) // 6)  # At least 15px or ~17% from edge
        away_from_edge = (
            (h_coords >= h1 + edge_margin) & (h_coords <= h2 - edge_margin) &
            (w_coords >= w1 + edge_margin) & (w_coords <= w2 - edge_margin)
        )
        if away_from_edge.sum() >= num_points:
            h_coords = h_coords[away_from_edge]
            w_coords = w_coords[away_from_edge]
            fg_probs = fg_probs[away_from_edge]
            num_available = len(h_coords)
        else:
            # Relax constraint if too few points
            edge_margin = max(8, min((h2 - h1), (w2 - w1)) // 10)
            away_from_edge = (
                (h_coords >= h1 + edge_margin) & (h_coords <= h2 - edge_margin) &
                (w_coords >= w1 + edge_margin) & (w_coords <= w2 - edge_margin)
            )
            if away_from_edge.sum() >= num_points:
                h_coords = h_coords[away_from_edge]
                w_coords = w_coords[away_from_edge]
                fg_probs = fg_probs[away_from_edge]
                num_available = len(h_coords)
    
    if num_available <= num_points:
        return np.stack([h_coords, w_coords], axis=1)
    
    # Stack coordinates for clustering
    coords = np.stack([h_coords, w_coords], axis=1)  # [N, 2]
    
    # Perform K-means clustering
    kmeans = KMeans(n_clusters=num_points, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(coords)  # [N]
    
    # Select highest probability point from each cluster
    selected_points = []
    for cluster_id in range(num_points):
        cluster_mask = cluster_labels == cluster_id
        if cluster_mask.sum() == 0:
            # Empty cluster - select a random point from remaining
            remaining_mask = ~np.isin(np.arange(num_available), 
                                     [p[0] if len(p) > 0 else -1 for p in selected_points])
            if remaining_mask.sum() > 0:
                selected_idx = np.random.choice(np.where(remaining_mask)[0])
                selected_points.append(coords[selected_idx])
            continue
        
        cluster_probs = fg_probs[cluster_mask]
        cluster_indices = np.where(cluster_mask)[0]
        
        # Get point with highest probability in this cluster
        best_in_cluster_idx = cluster_indices[np.argmax(cluster_probs)]
        selected_points.append(coords[best_in_cluster_idx])
    
    points = np.array(selected_points)  # [num_points, 2]
    return points


def sample_points_voronoi_partitioning(
    fg_coords: Tuple[np.ndarray, np.ndarray],
    fg_probs: np.ndarray,
    num_points: int,
    bbox: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
) -> np.ndarray:
    """
    Sample points using Voronoi partitioning for spatial diversity.
    First selects initial seeds (using FPS or top probabilities), then selects
    highest probability point from each Voronoi cell.
    
    Args:
        fg_coords: Tuple of (h_coords, w_coords) arrays
        fg_probs: Probabilities at those coordinates
        num_points: Number of points to sample (number of Voronoi seeds)
        bbox: Optional bounding box for boundary filtering
    
    Returns:
        points: Array of shape [num_points, 2] with [h, w] coordinates
    """
    h_coords, w_coords = fg_coords
    num_available = len(h_coords)
    
    if num_available <= num_points:
        return np.stack([h_coords, w_coords], axis=1)
    
    # Filter out edge points if bbox provided (stronger filtering)
    if bbox is not None:
        (h1, h2), (w1, w2) = bbox
        edge_margin = max(15, min((h2 - h1), (w2 - w1)) // 6)  # At least 15px or ~17% from edge
        away_from_edge = (
            (h_coords >= h1 + edge_margin) & (h_coords <= h2 - edge_margin) &
            (w_coords >= w1 + edge_margin) & (w_coords <= w2 - edge_margin)
        )
        if away_from_edge.sum() >= num_points:
            h_coords = h_coords[away_from_edge]
            w_coords = w_coords[away_from_edge]
            fg_probs = fg_probs[away_from_edge]
            num_available = len(h_coords)
        else:
            # Relax constraint if too few points
            edge_margin = max(8, min((h2 - h1), (w2 - w1)) // 10)
            away_from_edge = (
                (h_coords >= h1 + edge_margin) & (h_coords <= h2 - edge_margin) &
                (w_coords >= w1 + edge_margin) & (w_coords <= w2 - edge_margin)
            )
            if away_from_edge.sum() >= num_points:
                h_coords = h_coords[away_from_edge]
                w_coords = w_coords[away_from_edge]
                fg_probs = fg_probs[away_from_edge]
                num_available = len(h_coords)
    
    if num_available <= num_points:
        return np.stack([h_coords, w_coords], axis=1)
    
    # Stack coordinates
    coords = np.stack([h_coords, w_coords], axis=1)  # [N, 2]
    
    # Select initial seeds using FPS for better spatial distribution
    # (Alternative: could use top-k probabilities, but FPS ensures spatial spread)
    seed_points = sample_points_farthest_point_sampling(
        (h_coords, w_coords), fg_probs, num_points, bbox=bbox
    )  # [num_points, 2]
    
    # Compute Voronoi diagram
    try:
        vor = Voronoi(seed_points)
    except:
        # If Voronoi fails (e.g., degenerate case), fall back to FPS
        return seed_points
    
    # For each Voronoi cell, find which FG points belong to it
    # and select the one with highest probability
    selected_points = []
    
    for seed_idx in range(num_points):
        # Get the region (cell) corresponding to this seed
        region_idx = vor.point_region[seed_idx]
        if region_idx == -1:
            # Invalid region - use the seed point itself
            selected_points.append(seed_points[seed_idx])
            continue
        
        region = vor.regions[region_idx]
        if -1 in region or len(region) == 0:
            # Unbounded or empty region - use the seed point itself
            selected_points.append(seed_points[seed_idx])
            continue
        
        # Find all FG points that are closest to this seed (within Voronoi cell)
        # Compute distances from all FG points to all seeds
        distances_to_seeds = cdist(coords, seed_points)  # [N, num_points]
        closest_seed = distances_to_seeds.argmin(axis=1)  # [N] - which seed is closest
        
        # Get points in this Voronoi cell
        points_in_cell = closest_seed == seed_idx
        
        if points_in_cell.sum() == 0:
            # Empty cell - use seed point
            selected_points.append(seed_points[seed_idx])
        else:
            # Select highest probability point in this cell
            cell_probs = fg_probs[points_in_cell]
            cell_indices = np.where(points_in_cell)[0]
            best_in_cell_idx = cell_indices[np.argmax(cell_probs)]
            selected_points.append(coords[best_in_cell_idx])
    
    points = np.array(selected_points)  # [num_points, 2]
    return points


def sample_positive_points(
    fg_mask_2d: np.ndarray,
    probs_2d: np.ndarray,
    bbox: Tuple[Tuple[int, int], Tuple[int, int]],
    num_points: int = 10,
    method: str = "fps"
) -> np.ndarray:
    """
    Sample positive points from high-confidence FG inside bounding box.
    
    Args:
        fg_mask_2d: Binary foreground mask [H, W]
        probs_2d: Probability map [H, W]
        bbox: Bounding box ((h1, h2), (w1, w2))
        num_points: Number of points to sample
        method: Sampling method - one of:
            - "top_k_random": Original method - top-k by probability, then random
            - "fps": Farthest Point Sampling for spatial diversity (default)
            - "kmeans": K-means clustering, select highest prob from each cluster
            - "voronoi": Voronoi partitioning, select highest prob from each cell
    
    Returns:
        points: Array of shape [num_points, 2] with [h, w] coordinates
    """
    (h1, h2), (w1, w2) = bbox
    
    bbox_mask = np.zeros_like(fg_mask_2d, dtype=bool)
    bbox_mask[h1:h2, w1:w2] = True
    
    fg_inside_bbox = fg_mask_2d & bbox_mask
    fg_coords = np.where(fg_inside_bbox)
    
    if len(fg_coords[0]) == 0:
        # Fallback: sample from bbox if no FG inside
        h_coords = np.arange(h1, h2)
        w_coords = np.arange(w1, w2)
        h_grid, w_grid = np.meshgrid(h_coords, w_coords, indexing='ij')
        all_coords = np.stack([h_grid.flatten(), w_grid.flatten()], axis=1)
        if len(all_coords) > num_points:
            indices = np.random.choice(len(all_coords), num_points, replace=False)
            return all_coords[indices]
        return all_coords
    
    # Get coordinates and probabilities
    h_coords = fg_coords[0]
    w_coords = fg_coords[1]
    fg_probs = probs_2d[fg_coords]
    
    num_available = len(h_coords)
    if num_available <= num_points:
        # Not enough points - return all
        return np.stack([h_coords, w_coords], axis=1)
    
    # Apply selected sampling method
    if method == "top_k_random":
        # Original method: top-k by probability, then random
        sort_idx = np.argsort(fg_probs)[::-1]
        top_k = min(num_points * 2, num_available)
        top_indices = sort_idx[:top_k]
        if top_k > num_points:
            selected = np.random.choice(top_k, num_points, replace=False)
            selected_indices = top_indices[selected]
        else:
            selected_indices = top_indices
        
        points = np.stack([
            h_coords[selected_indices],
            w_coords[selected_indices]
        ], axis=1)
        
    elif method == "fps":
        points = sample_points_farthest_point_sampling(
            (h_coords, w_coords), fg_probs, num_points, bbox=bbox
        )
        
    elif method == "kmeans":
        points = sample_points_kmeans_clustering(
            (h_coords, w_coords), fg_probs, num_points, bbox=bbox
        )
        
    elif method == "voronoi":
        points = sample_points_voronoi_partitioning(
            (h_coords, w_coords), fg_probs, num_points, bbox=bbox
        )
        
    else:
        raise ValueError(f"Unknown sampling method: {method}. "
                        f"Must be one of: 'top_k_random', 'fps', 'kmeans', 'voronoi'")
    
    # Validate all points are within FG mask
    if len(points) > 0:
        valid_points = []
        for point in points:
            h, w = int(point[0]), int(point[1])
            if 0 <= h < fg_mask_2d.shape[0] and 0 <= w < fg_mask_2d.shape[1]:
                if fg_mask_2d[h, w]:
                    valid_points.append(point)
        
        if len(valid_points) < num_points:
            # If we lost points, fill from remaining FG
            remaining_fg_coords = np.where(fg_mask_2d & bbox_mask)
            if len(remaining_fg_coords[0]) > 0:
                remaining_h = remaining_fg_coords[0]
                remaining_w = remaining_fg_coords[1]
                # Remove already selected points
                selected_set = set([(int(p[0]), int(p[1])) for p in valid_points])
                remaining_list = [(h, w) for h, w in zip(remaining_h, remaining_w) 
                                 if (h, w) not in selected_set]
                if len(remaining_list) > 0:
                    needed = num_points - len(valid_points)
                    additional = np.random.choice(len(remaining_list), 
                                                  min(needed, len(remaining_list)), 
                                                  replace=False)
                    for idx in additional:
                        h, w = remaining_list[idx]
                        valid_points.append(np.array([h, w]))
        
        points = np.array(valid_points[:num_points]) if len(valid_points) > 0 else points
    
    return points


def sample_negative_points(
    uncertain_mask_2d: np.ndarray,
    probs_2d: np.ndarray,
    bbox: Tuple[Tuple[int, int], Tuple[int, int]],
    num_points: int = 5,
    upper_prob_bound: float = 0.5
) -> np.ndarray:
    """
    Sample negative points from uncertain regions using low-probability filtering
    and Voronoi partitioning for spatial diversity.
    
    Args:
        uncertain_mask_2d: Binary uncertain mask [H, W]
        probs_2d: Probability map [H, W]
        bbox: Bounding box ((h1, h2), (w1, w2))
        num_points: Number of points to sample
        upper_prob_bound: Upper bound for probability (default: 0.5)
                          Points with prob <= upper_prob_bound are considered
    
    Returns:
        points: Array of shape [num_points, 2] with [h, w] coordinates
    """
    (h1, h2), (w1, w2) = bbox
    
    # Filter uncertain regions to only low-probability ones (prob <= upper_bound)
    low_prob_uncertain = uncertain_mask_2d & (probs_2d <= upper_prob_bound)
    
    # Get coordinates within bbox
    bbox_mask = np.zeros_like(uncertain_mask_2d, dtype=bool)
    bbox_mask[h1:h2, w1:w2] = True
    
    # Combine: low-probability uncertain regions within bbox
    candidate_mask = low_prob_uncertain & bbox_mask
    candidate_coords = np.where(candidate_mask)
    
    if len(candidate_coords[0]) == 0:
        # Fallback: use all uncertain regions if no low-prob ones
        candidate_mask = uncertain_mask_2d & bbox_mask
        candidate_coords = np.where(candidate_mask)
    
    if len(candidate_coords[0]) == 0:
        # No candidates - return empty or fallback to bbox center
        center_h, center_w = (h1 + h2) // 2, (w1 + w2) // 2
        return np.array([[center_h, center_w]] * num_points)
    
    h_coords = candidate_coords[0]
    w_coords = candidate_coords[1]
    candidate_probs = probs_2d[candidate_coords]
    
    num_available = len(h_coords)
    if num_available <= num_points:
        # Not enough points - return all
        return np.stack([h_coords, w_coords], axis=1)
    
    # Stack coordinates for Voronoi
    coords = np.stack([h_coords, w_coords], axis=1)  # [N, 2]
    
    # Use FPS to select initial seeds for Voronoi partitioning
    # This ensures seeds are well-distributed
    seed_points = sample_points_farthest_point_sampling(
        (h_coords, w_coords), candidate_probs, num_points, bbox=bbox
    )  # [num_points, 2]
    
    # Compute Voronoi diagram
    try:
        vor = Voronoi(seed_points)
    except:
        # If Voronoi fails, return FPS seeds
        return seed_points
    
    # For each Voronoi cell, find the medoid (point closest to cell center)
    # that actually lies within the uncertain region
    selected_points = []
    
    for seed_idx in range(num_points):
        # Get the region (cell) corresponding to this seed
        region_idx = vor.point_region[seed_idx]
        if region_idx == -1:
            # Invalid region - use the seed point itself
            selected_points.append(seed_points[seed_idx])
            continue
        
        region = vor.regions[region_idx]
        if -1 in region or len(region) == 0:
            # Unbounded or empty region - use the seed point itself
            selected_points.append(seed_points[seed_idx])
            continue
        
        # Find all candidate points that are closest to this seed (within Voronoi cell)
        distances_to_seeds = cdist(coords, seed_points)  # [N, num_points]
        closest_seed = distances_to_seeds.argmin(axis=1)  # [N] - which seed is closest
        
        # Get points in this Voronoi cell
        points_in_cell = closest_seed == seed_idx
        
        if points_in_cell.sum() == 0:
            # Empty cell - use seed point
            selected_points.append(seed_points[seed_idx])
        else:
            # Find medoid: point closest to the cell center (seed)
            cell_coords = coords[points_in_cell]  # [M, 2]
            cell_indices = np.where(points_in_cell)[0]
            
            # Distance from each point in cell to the seed (cell center)
            distances_to_seed = np.linalg.norm(
                cell_coords - seed_points[seed_idx], axis=1
            )
            
            # Select point with minimum distance (medoid)
            medoid_idx_in_cell = np.argmin(distances_to_seed)
            medoid_global_idx = cell_indices[medoid_idx_in_cell]
            selected_points.append(coords[medoid_global_idx])
    
    points = np.array(selected_points)  # [num_points, 2]
    return points


def sample_positive_points_multiview(
    fg_mask: np.ndarray,
    probs: np.ndarray,
    view_bboxes: Dict[str, Dict],
    num_points_per_view: int = 5,
    method: str = "fps"
) -> np.ndarray:
    """
    Sample positive points from all three views and combine into 3D coordinates.
    
    Args:
        fg_mask: 3D foreground mask [D, H, W]
        probs: 3D probability map [D, H, W]
        view_bboxes: Output from construct_bounding_box_multiview()
        num_points_per_view: Number of points to sample per view
        method: Sampling method ('fps', 'kmeans', 'voronoi', 'top_k_random')
    
    Returns:
        points_3d: Array of shape [N, 3] with [d, h, w] coordinates
                   where N <= 3 * num_points_per_view (duplicates removed)
    """
    all_points_3d = []
    
    for view in ['axial', 'coronal', 'sagittal']:
        view_data = view_bboxes[view]
        slice_idx = view_data['slice_idx']
        bbox_2d = view_data['bbox_2d']
        
        # Get 2D slices
        fg_2d, coord_to_3d = get_2d_slice_and_coords(fg_mask, slice_idx, view)
        prob_2d, _ = get_2d_slice_and_coords(probs, slice_idx, view)
        
        # Sample 2D points
        points_2d = sample_positive_points(
            fg_2d.astype(bool), prob_2d, bbox_2d,
            num_points=num_points_per_view, method=method
        )
        
        # Convert to 3D
        for pt in points_2d:
            row, col = int(pt[0]), int(pt[1])
            d, h, w = coord_to_3d(row, col)
            all_points_3d.append([d, h, w])
    
    # Remove duplicates (same 3D coordinate from different views)
    if len(all_points_3d) > 0:
        all_points_3d = np.array(all_points_3d)
        # Use np.unique with axis=0 to remove duplicate rows
        unique_points = np.unique(all_points_3d, axis=0)
        return unique_points
    
    return np.array(all_points_3d)


def sample_negative_points_multiview(
    uncertain_mask: np.ndarray,
    probs: np.ndarray,
    view_bboxes: Dict[str, Dict],
    num_points_per_view: int = 3,
    upper_prob_bound: float = 0.5
) -> np.ndarray:
    """
    Sample negative points from all three views and combine into 3D coordinates.
    
    Args:
        uncertain_mask: 3D uncertain mask [D, H, W]
        probs: 3D probability map [D, H, W]
        view_bboxes: Output from construct_bounding_box_multiview()
        num_points_per_view: Number of points to sample per view
        upper_prob_bound: Upper bound for probability filtering
    
    Returns:
        points_3d: Array of shape [N, 3] with [d, h, w] coordinates
                   where N <= 3 * num_points_per_view (duplicates removed)
    """
    all_points_3d = []
    
    for view in ['axial', 'coronal', 'sagittal']:
        view_data = view_bboxes[view]
        slice_idx = view_data['slice_idx']
        bbox_2d = view_data['bbox_2d']
        
        # Get 2D slices
        uc_2d, coord_to_3d = get_2d_slice_and_coords(uncertain_mask, slice_idx, view)
        prob_2d, _ = get_2d_slice_and_coords(probs, slice_idx, view)
        
        # Sample 2D points
        points_2d = sample_negative_points(
            uc_2d.astype(bool), prob_2d, bbox_2d,
            num_points=num_points_per_view, upper_prob_bound=upper_prob_bound
        )
        
        # Convert to 3D
        for pt in points_2d:
            row, col = int(pt[0]), int(pt[1])
            d, h, w = coord_to_3d(row, col)
            all_points_3d.append([d, h, w])
    
    # Remove duplicates
    if len(all_points_3d) > 0:
        all_points_3d = np.array(all_points_3d)
        unique_points = np.unique(all_points_3d, axis=0)
        return unique_points
    
    return np.array(all_points_3d)


def construct_scribbles_multiview(
    fg_mask: np.ndarray,
    uncertain_mask: np.ndarray,
    slice_indices: Dict[str, int],
    radius: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct scribbles from all three views and combine into 3D masks.
    
    Args:
        fg_mask: 3D foreground mask [D, H, W]
        uncertain_mask: 3D uncertain mask [D, H, W]
        slice_indices: Dict with 'axial', 'coronal', 'sagittal' slice indices
        radius: Morphological operation radius. If None, auto-computed.
    
    Returns:
        pos_scribble: 3D binary mask [D, H, W] with positive scribbles from all views
        neg_scribble: 3D binary mask [D, H, W] with negative scribbles from all views
    """
    D, H, W = fg_mask.shape
    pos_scribble = np.zeros((D, H, W), dtype=np.uint8)
    neg_scribble = np.zeros((D, H, W), dtype=np.uint8)
    
    for view in ['axial', 'coronal', 'sagittal']:
        slice_idx = slice_indices[view]
        
        # Get 2D slices
        fg_2d, _ = get_2d_slice_and_coords(fg_mask, slice_idx, view)
        uc_2d, _ = get_2d_slice_and_coords(uncertain_mask, slice_idx, view)
        
        fg_2d = fg_2d.astype(bool)
        uc_2d = uc_2d.astype(bool)
        
        # Determine radius from foreground mask thickness
        current_radius = radius
        if current_radius is None:
            if fg_2d.sum() > 0:
                avg_thickness = compute_mask_thickness(fg_2d)
                current_radius = max(1, min(int(avg_thickness * 0.3), 5))
                if current_radius < 2:
                    current_radius = 2
            else:
                current_radius = 2
        
        # Create structuring element
        struct_element = create_disk_structuring_element(current_radius)
        
        # Construct positive scribble: erode foreground
        if fg_2d.sum() > 0:
            pos_mask_2d = binary_erosion(fg_2d, structure=struct_element)
        else:
            pos_mask_2d = np.zeros_like(fg_2d, dtype=bool)
        
        # Construct negative scribble: dilate uncertain, subtract uncertain and foreground
        if uc_2d.sum() > 0:
            dilated_uncertain = binary_dilation(uc_2d, structure=struct_element)
            neg_mask_2d = dilated_uncertain & (~uc_2d) & (~fg_2d)
        else:
            neg_mask_2d = np.zeros_like(uc_2d, dtype=bool)
        
        # Place 2D scribbles into 3D volume (OR with existing)
        if view == 'axial':
            pos_scribble[slice_idx, :, :] |= pos_mask_2d.astype(np.uint8)
            neg_scribble[slice_idx, :, :] |= neg_mask_2d.astype(np.uint8)
        elif view == 'coronal':
            pos_scribble[:, slice_idx, :] |= pos_mask_2d.astype(np.uint8)
            neg_scribble[:, slice_idx, :] |= neg_mask_2d.astype(np.uint8)
        elif view == 'sagittal':
            pos_scribble[:, :, slice_idx] |= pos_mask_2d.astype(np.uint8)
            neg_scribble[:, :, slice_idx] |= neg_mask_2d.astype(np.uint8)
    
    return pos_scribble, neg_scribble


def generate_prompts_multiview(
    fg_mask: np.ndarray,
    uncertain_mask: np.ndarray,
    probs: np.ndarray,
    bbox_padding: int = 5,
    bbox_min_size: int = 64,
    bbox_max_size: int = 192,
    num_pos_points_per_view: int = 5,
    num_neg_points_per_view: int = 3,
    point_sampling_method: str = "fps",
    neg_upper_prob_bound: float = 0.5,
    scribble_radius: Optional[int] = None
) -> Dict:
    """
    Generate comprehensive prompts using information from all three views.
    
    This is a convenience function that combines all multiview operations
    into a single call.
    
    Args:
        fg_mask: 3D foreground mask [D, H, W]
        uncertain_mask: 3D uncertain mask [D, H, W]
        probs: 3D probability map [D, H, W]
        bbox_padding: Padding for bounding boxes
        bbox_min_size: Minimum bbox dimension
        bbox_max_size: Maximum bbox dimension
        num_pos_points_per_view: Number of positive points per view
        num_neg_points_per_view: Number of negative points per view
        point_sampling_method: Method for point sampling
        neg_upper_prob_bound: Upper probability bound for negative points
        scribble_radius: Radius for scribble morphological operations
    
    Returns:
        Dictionary containing:
            - 'slice_indices': Dict with slice indices per view
            - 'view_bboxes': Dict with bbox info per view
            - 'tight_bbox_3d': Combined tight 3D bbox [[d1,d2], [h1,h2], [w1,w2]]
            - 'positive_points_3d': Array [N, 3] of positive point coordinates
            - 'negative_points_3d': Array [N, 3] of negative point coordinates
            - 'positive_scribble': 3D positive scribble mask
            - 'negative_scribble': 3D negative scribble mask
    """
    # Step 1: Get best slices for each view
    slice_indices = get_slice_with_maximal_foreground_multiview(fg_mask)
    
    # Step 2: Construct bounding boxes for each view
    view_bboxes = construct_bounding_box_multiview(
        fg_mask, uncertain_mask, slice_indices,
        padding=bbox_padding, min_size=bbox_min_size, max_size=bbox_max_size
    )
    
    # Step 3: Construct tight 3D bounding box
    tight_bbox_3d = construct_tight_3d_bbox_from_views(view_bboxes, fg_mask)
    
    # Step 4: Sample positive points from all views
    pos_points_3d = sample_positive_points_multiview(
        fg_mask, probs, view_bboxes,
        num_points_per_view=num_pos_points_per_view,
        method=point_sampling_method
    )
    
    # Step 5: Sample negative points from all views
    neg_points_3d = sample_negative_points_multiview(
        uncertain_mask, probs, view_bboxes,
        num_points_per_view=num_neg_points_per_view,
        upper_prob_bound=neg_upper_prob_bound
    )
    
    # Step 6: Construct scribbles from all views
    pos_scribble, neg_scribble = construct_scribbles_multiview(
        fg_mask, uncertain_mask, slice_indices,
        radius=scribble_radius
    )
    
    return {
        'slice_indices': slice_indices,
        'view_bboxes': view_bboxes,
        'tight_bbox_3d': tight_bbox_3d,
        'positive_points_3d': pos_points_3d,
        'negative_points_3d': neg_points_3d,
        'positive_scribble': pos_scribble,
        'negative_scribble': neg_scribble,
    }


def generate_prompts_multiview_per_view(
    fg_mask: np.ndarray,
    uncertain_mask: np.ndarray,
    probs: np.ndarray,
    bbox_padding: int = 5,
    bbox_min_size: int = 64,
    bbox_max_size: int = 192,
    num_pos_points: int = 10,
    num_neg_points: int = 5,
    point_sampling_method: str = "fps",
    neg_upper_prob_bound: float = 0.5,
    scribble_radius: Optional[int] = None
) -> Dict:
    """
    Generate prompts from all three views, keeping each view's outputs SEPARATE.
    
    This function is useful when you need individual prompts from each view
    (axial, coronal, sagittal) rather than combined/fused prompts.
    
    Args:
        fg_mask: 3D foreground mask [D, H, W]
        uncertain_mask: 3D uncertain mask [D, H, W]
        probs: 3D probability map [D, H, W]
        bbox_padding: Padding for bounding boxes
        bbox_min_size: Minimum bbox dimension
        bbox_max_size: Maximum bbox dimension
        num_pos_points: Number of positive points to sample per view
        num_neg_points: Number of negative points to sample per view
        point_sampling_method: Method for point sampling ('fps', 'kmeans', etc.)
        neg_upper_prob_bound: Upper probability bound for negative points
        scribble_radius: Radius for scribble morphological operations (None=auto)
    
    Returns:
        Dictionary containing:
            - 'slice_indices': Dict {'axial': int, 'coronal': int, 'sagittal': int}
            - 'bboxes': Dict with per-view 3D bboxes
                - 'axial': [[d1, d2], [h1, h2], [w1, w2]]
                - 'coronal': [[d1, d2], [h1, h2], [w1, w2]]
                - 'sagittal': [[d1, d2], [h1, h2], [w1, w2]]
            - 'bbox_areas': Dict with per-view 2D bbox areas (for sorting by size)
                - 'axial': int (area in pixels)
                - 'coronal': int
                - 'sagittal': int
            - 'positive_points': Dict with per-view 3D points
                - 'axial': [N, 3] array of (d, h, w) coords
                - 'coronal': [N, 3] array
                - 'sagittal': [N, 3] array
            - 'negative_points': Dict with per-view 3D points (same structure)
            - 'positive_scribbles': Dict with per-view 3D scribble masks
                - 'axial': [D, H, W] mask (scribble only at axial slice)
                - 'coronal': [D, H, W] mask
                - 'sagittal': [D, H, W] mask
            - 'negative_scribbles': Dict with per-view 3D scribble masks
    """
    D, H, W = fg_mask.shape
    
    # Step 1: Get best slices for each view
    slice_indices = get_slice_with_maximal_foreground_multiview(fg_mask)
    
    # Step 2: Construct bounding boxes for each view
    view_bboxes_raw = construct_bounding_box_multiview(
        fg_mask, uncertain_mask, slice_indices,
        padding=bbox_padding, min_size=bbox_min_size, max_size=bbox_max_size
    )
    
    # Initialize output containers
    bboxes = {}
    bbox_areas = {}
    positive_points = {}
    negative_points = {}
    positive_scribbles = {}
    negative_scribbles = {}
    
    for view in ['axial', 'coronal', 'sagittal']:
        view_data = view_bboxes_raw[view]
        view_slice_idx = slice_indices[view]
        bbox_2d = view_data['bbox_2d']
        
        # Store 3D bbox
        bboxes[view] = view_data['bbox_3d']
        
        # Compute 2D bbox area (the area of the slice bbox)
        (row1, row2), (col1, col2) = bbox_2d
        area = (row2 - row1) * (col2 - col1)
        bbox_areas[view] = area
        
        # Get 2D slices for this view
        fg_2d, coord_to_3d = get_2d_slice_and_coords(fg_mask, view_slice_idx, view)
        uc_2d, _ = get_2d_slice_and_coords(uncertain_mask, view_slice_idx, view)
        prob_2d, _ = get_2d_slice_and_coords(probs, view_slice_idx, view)
        
        fg_2d = fg_2d.astype(bool)
        uc_2d = uc_2d.astype(bool)
        
        # Sample positive points
        points_2d = sample_positive_points(
            fg_2d, prob_2d, bbox_2d,
            num_points=num_pos_points, method=point_sampling_method
        )
        if len(points_2d) > 0:
            pos_pts_3d = np.array([coord_to_3d(int(p[0]), int(p[1])) for p in points_2d])
        else:
            pos_pts_3d = np.zeros((0, 3), dtype=np.int64)
        positive_points[view] = pos_pts_3d
        
        # Sample negative points
        points_2d = sample_negative_points(
            uc_2d, prob_2d, bbox_2d,
            num_points=num_neg_points, upper_prob_bound=neg_upper_prob_bound
        )
        if len(points_2d) > 0:
            neg_pts_3d = np.array([coord_to_3d(int(p[0]), int(p[1])) for p in points_2d])
        else:
            neg_pts_3d = np.zeros((0, 3), dtype=np.int64)
        negative_points[view] = neg_pts_3d
        
        # Construct scribbles
        # Auto-compute radius if not provided
        current_radius = scribble_radius
        if current_radius is None:
            if fg_2d.sum() > 0:
                avg_thickness = compute_mask_thickness(fg_2d)
                current_radius = max(2, min(int(avg_thickness * 0.3), 5))
            else:
                current_radius = 2
        
        struct_element = create_disk_structuring_element(current_radius)
        
        # Positive scribble: erode FG
        if fg_2d.sum() > 0:
            pos_2d = binary_erosion(fg_2d, structure=struct_element)
        else:
            pos_2d = np.zeros_like(fg_2d, dtype=bool)
        
        # Negative scribble: dilate UC, subtract UC and FG
        if uc_2d.sum() > 0:
            dilated_uc = binary_dilation(uc_2d, structure=struct_element)
            neg_2d = dilated_uc & (~uc_2d) & (~fg_2d)
        else:
            neg_2d = np.zeros_like(uc_2d, dtype=bool)
        
        # Create 3D masks with scribbles only at this view's slice
        pos_scribble_3d = np.zeros((D, H, W), dtype=np.uint8)
        neg_scribble_3d = np.zeros((D, H, W), dtype=np.uint8)
        
        if view == 'axial':
            pos_scribble_3d[view_slice_idx, :, :] = pos_2d.astype(np.uint8)
            neg_scribble_3d[view_slice_idx, :, :] = neg_2d.astype(np.uint8)
        elif view == 'coronal':
            pos_scribble_3d[:, view_slice_idx, :] = pos_2d.astype(np.uint8)
            neg_scribble_3d[:, view_slice_idx, :] = neg_2d.astype(np.uint8)
        elif view == 'sagittal':
            pos_scribble_3d[:, :, view_slice_idx] = pos_2d.astype(np.uint8)
            neg_scribble_3d[:, :, view_slice_idx] = neg_2d.astype(np.uint8)
        
        positive_scribbles[view] = pos_scribble_3d
        negative_scribbles[view] = neg_scribble_3d
    
    return {
        'slice_indices': slice_indices,
        'bboxes': bboxes,
        'bbox_areas': bbox_areas,
        'positive_points': positive_points,
        'negative_points': negative_points,
        'positive_scribbles': positive_scribbles,
        'negative_scribbles': negative_scribbles,
    }
