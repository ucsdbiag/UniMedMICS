"""
Simple, invertible preprocessing utilities for DHW `.npz` volumes.

Primary goal (for multimodal registration):
- Reduce "zoomed out" FOV by cropping tightly around non-zero foreground voxels,
  while keeping enough margin and preserving the ability to map predictions back
  into the original (D, H, W) space for Dice computation.

Assumptions:
- Inputs are `.npz` files with keys: `imgs`, `gts`, `spacing`
- Arrays are in DHW order (Depth, Height, Width)
- Foreground is defined as `imgs != 0` (non-zero voxels)

This script NEVER modifies original data on disk.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class CropMeta:
    """Metadata required to invert a crop back to original space."""

    original_shape: Tuple[int, int, int]  # (D, H, W)
    # Inclusive-exclusive bounds: [d0:d1, h0:h1, w0:w1]
    d0: int
    d1: int
    h0: int
    h1: int
    w0: int
    w1: int

    def as_dict(self) -> Dict[str, int | Tuple[int, int, int]]:
        return {
            "original_shape": self.original_shape,
            "d0": self.d0,
            "d1": self.d1,
            "h0": self.h0,
            "h1": self.h1,
            "w0": self.w0,
            "w1": self.w1,
        }

    @property
    def cropped_shape(self) -> Tuple[int, int, int]:
        return (self.d1 - self.d0, self.h1 - self.h0, self.w1 - self.w0)


def load_npz(npz_path: str | Path) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    data = np.load(str(npz_path), allow_pickle=True)
    imgs = data["imgs"]
    gts = data["gts"]
    spacing = tuple(np.asarray(data["spacing"]).tolist())
    if imgs.ndim != 3 or gts.ndim != 3:
        raise ValueError(f"Expected 3D DHW arrays. Got imgs {imgs.shape}, gts {gts.shape}")
    if imgs.shape != gts.shape:
        raise ValueError(f"imgs and gts must have same shape. Got {imgs.shape} vs {gts.shape}")
    return imgs, gts, spacing  # type: ignore[return-value]


def compute_nonzero_bbox_dhw(
    img: np.ndarray,
    margin: Tuple[int, int, int] = (0, 0, 0),
    min_size: Tuple[int, int, int] = (1, 1, 1),
) -> CropMeta:
    """
    Compute a tight bounding box around non-zero voxels in a DHW volume.

    Returns CropMeta with bounds clamped to volume size.
    If the volume has no non-zero voxels, returns full-volume bounds.
    """
    if img.ndim != 3:
        raise ValueError(f"Expected DHW 3D array, got shape {img.shape}")

    D, H, W = img.shape
    fg = img != 0

    if not np.any(fg):
        return CropMeta(original_shape=(D, H, W), d0=0, d1=D, h0=0, h1=H, w0=0, w1=W)

    dz, dy, dx = np.where(fg)
    d0 = int(dz.min())
    d1 = int(dz.max()) + 1
    h0 = int(dy.min())
    h1 = int(dy.max()) + 1
    w0 = int(dx.min())
    w1 = int(dx.max()) + 1

    md, mh, mw = margin
    d0 = max(0, d0 - md)
    h0 = max(0, h0 - mh)
    w0 = max(0, w0 - mw)
    d1 = min(D, d1 + md)
    h1 = min(H, h1 + mh)
    w1 = min(W, w1 + mw)

    # Ensure at least min_size by expanding around current center (clamped).
    minD, minH, minW = min_size

    def _ensure_min(span0: int, span1: int, min_span: int, max_len: int) -> Tuple[int, int]:
        span = span1 - span0
        if span >= min_span:
            return span0, span1
        need = min_span - span
        left = need // 2
        right = need - left
        span0 = max(0, span0 - left)
        span1 = min(max_len, span1 + right)
        # If clamping prevented reaching min_span, try shifting window.
        span = span1 - span0
        if span < min_span:
            if span0 == 0:
                span1 = min(max_len, span0 + min_span)
            elif span1 == max_len:
                span0 = max(0, span1 - min_span)
        return span0, span1

    d0, d1 = _ensure_min(d0, d1, minD, D)
    h0, h1 = _ensure_min(h0, h1, minH, H)
    w0, w1 = _ensure_min(w0, w1, minW, W)

    return CropMeta(original_shape=(D, H, W), d0=d0, d1=d1, h0=h0, h1=h1, w0=w0, w1=w1)


def crop_dhw(x: np.ndarray, meta: CropMeta) -> np.ndarray:
    if x.shape != meta.original_shape:
        raise ValueError(f"Shape mismatch: x {x.shape} vs meta.original_shape {meta.original_shape}")
    return x[meta.d0 : meta.d1, meta.h0 : meta.h1, meta.w0 : meta.w1]


def uncrop_dhw(
    cropped: np.ndarray,
    meta: CropMeta,
    *,
    fill_value: float | int = 0,
    dtype: Optional[np.dtype] = None,
) -> np.ndarray:
    """
    Place a cropped DHW array back into a full-size DHW canvas using meta.
    Useful for mapping predictions back to original space for Dice.
    """
    target_dtype = dtype if dtype is not None else cropped.dtype
    full = np.full(meta.original_shape, fill_value, dtype=target_dtype)
    expected = meta.cropped_shape
    if cropped.shape != expected:
        raise ValueError(f"cropped shape {cropped.shape} != expected {expected} from meta")
    full[meta.d0 : meta.d1, meta.h0 : meta.h1, meta.w0 : meta.w1] = cropped.astype(target_dtype, copy=False)
    return full


def _normalize_for_display(img2d: np.ndarray) -> np.ndarray:
    x = img2d.astype(np.float32, copy=False)
    # Robust scaling for CT/MR; handles constant images.
    lo = float(np.percentile(x, 1.0))
    hi = float(np.percentile(x, 99.0))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    x = (x - lo) / (hi - lo)
    return np.clip(x, 0.0, 1.0)


def save_before_after_png(
    img: np.ndarray,
    cropped_img: np.ndarray,
    meta: CropMeta,
    out_png: Path,
    *,
    title: str = "",
) -> None:
    """
    Save a quick 2x2 visualization:
    - original mid slice (D axis)
    - original mid slice with crop rectangle
    - cropped mid slice
    - uncropped(cropped) mid slice (should match original inside bbox)
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    out_png.parent.mkdir(parents=True, exist_ok=True)

    d_mid_orig = img.shape[0] // 2
    d_mid_crop = cropped_img.shape[0] // 2

    orig2d = _normalize_for_display(img[d_mid_orig])
    crop2d = _normalize_for_display(cropped_img[d_mid_crop])
    uncropped = uncrop_dhw(cropped_img, meta, fill_value=0, dtype=img.dtype)
    unc2d = _normalize_for_display(uncropped[d_mid_orig])

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    if title:
        fig.suptitle(title)

    ax = axes[0, 0]
    ax.imshow(orig2d, cmap="gray")
    ax.set_title(f"Original (D mid={d_mid_orig})")
    ax.axis("off")

    ax = axes[0, 1]
    ax.imshow(orig2d, cmap="gray")
    rect = patches.Rectangle(
        (meta.w0, meta.h0),
        meta.w1 - meta.w0,
        meta.h1 - meta.h0,
        linewidth=2,
        edgecolor="lime",
        facecolor="none",
    )
    ax.add_patch(rect)
    ax.set_title("Original + crop bbox (H/W)")
    ax.axis("off")

    ax = axes[1, 0]
    ax.imshow(crop2d, cmap="gray")
    ax.set_title(f"Cropped (D mid={d_mid_crop}) shape={cropped_img.shape}")
    ax.axis("off")

    ax = axes[1, 1]
    ax.imshow(unc2d, cmap="gray")
    ax.set_title("Uncropped(cropped) into original space")
    ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Invertible non-zero foreground crop for DHW npz volumes.")
    parser.add_argument(
        "--datasets_root",
        type=str,
        default="/playpen-raid1/soumitri/autoprompt3dmedseg/datasets_npz",
        help="Root directory containing dataset folders (e.g., BTCV, CHAOS_T2).",
    )
    parser.add_argument("--dataset", type=str, required=True, help="Dataset folder name, e.g. BTCV or CHAOS_T2")
    parser.add_argument("--case", type=str, required=True, help="Case filename, e.g. 0001.npz or MR_*.npz")
    parser.add_argument("--margin", type=int, nargs=3, default=(0, 0, 0), help="Margin in voxels (D H W).")
    parser.add_argument("--min_size", type=int, nargs=3, default=(1, 1, 1), help="Minimum crop size (D H W).")
    parser.add_argument("--out_dir", type=str, default="preproc_viz", help="Where to write PNG visualizations.")
    args = parser.parse_args()

    npz_path = Path(args.datasets_root) / args.dataset / args.case
    imgs, gts, spacing = load_npz(npz_path)

    meta = compute_nonzero_bbox_dhw(imgs, margin=tuple(args.margin), min_size=tuple(args.min_size))
    cropped_imgs = crop_dhw(imgs, meta)
    cropped_gts = crop_dhw(gts, meta)

    # Sanity: uncropping should restore the crop region exactly.
    unc = uncrop_dhw(cropped_imgs, meta, fill_value=0, dtype=imgs.dtype)
    assert unc.shape == imgs.shape
    assert np.all(unc[meta.d0 : meta.d1, meta.h0 : meta.h1, meta.w0 : meta.w1] == cropped_imgs)

    out_dir = Path(args.out_dir)
    out_png = out_dir / f"{args.dataset}__{Path(args.case).stem}__crop.png"
    save_before_after_png(
        imgs,
        cropped_imgs,
        meta,
        out_png,
        title=f"{args.dataset}/{args.case} spacing={tuple(np.asarray(spacing).round(4))} bbox={meta.cropped_shape}",
    )

    print("Loaded:", str(npz_path))
    print("Spacing:", spacing)
    print("Original shape:", imgs.shape, "dtype:", imgs.dtype)
    print("Crop bbox (d0:d1,h0:h1,w0:w1):", (meta.d0, meta.d1, meta.h0, meta.h1, meta.w0, meta.w1))
    print("Cropped shape:", cropped_imgs.shape)
    print("Wrote visualization:", str(out_png))
    # Note: We do NOT write any cropped npz to disk by default.


if __name__ == "__main__":
    main()

