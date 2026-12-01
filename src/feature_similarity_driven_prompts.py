import warnings
warnings.filterwarnings("ignore")
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict
from scipy.ndimage import binary_erosion
from sklearn.cluster import MiniBatchKMeans

ANATOMIX_CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "ckpt", "anatomix", "anatomix.pth")

# ── Anatomix UNet (inlined from arXiv:2411.02372 codebase) ──────────────

def _get_norm(ndims, norm, n_features):
    if norm == "batch":
        return getattr(nn, f"BatchNorm{ndims}d")(n_features)
    if norm == "instance":
        return getattr(nn, f"InstanceNorm{ndims}d")(n_features, track_running_stats=False)
    return None

def _get_act(activation):
    return {"relu": nn.ReLU(True), "lrelu": nn.LeakyReLU(0.3, True),
            "elu": nn.ELU(), "tanh": nn.Tanh()}.get(activation)


class AnatomixUNet(nn.Module):
    def __init__(self, ndims=3, in_ch=1, out_ch=16, num_downs=4, ngf=16,
                 norm="batch", activation="lrelu", pad_type="reflect",
                 doubleconv=True, pooling="Max", interp="nearest"):
        super().__init__()
        use_bias = norm == "instance"
        Conv = getattr(nn, f"Conv{ndims}d")
        Pool = getattr(nn, f"{pooling}Pool{ndims}d")
        Act = _get_act(activation)

        model = []
        # initial conv
        model.append(Conv(in_ch, ngf, 3, 1, bias=use_bias, padding="same", padding_mode=pad_type))
        n = _get_norm(ndims, norm, ngf)
        if n: model.append(n)
        if Act: model.append(Act)

        self.encoder_idx, self.decoder_idx = [], []
        in_f = ngf
        for i in range(num_downs):
            mult = 1 if i == 0 else 2
            out_f = in_f * mult
            model.append(Conv(in_f, out_f, 3, 1, bias=use_bias, padding="same", padding_mode=pad_type))
            n = _get_norm(ndims, norm, out_f)
            if n: model.append(n)
            if Act: model.append(Act)
            if doubleconv:
                model.append(Conv(out_f, out_f, 3, 1, bias=use_bias, padding="same", padding_mode=pad_type))
                n = _get_norm(ndims, norm, out_f)
                if n: model.append(n)
                if Act: model.append(Act)
            self.encoder_idx.append(len(model) - 1)
            model.append(Pool(2))
            in_f = out_f

        # bottleneck
        model.append(Conv(in_f, in_f * 2, 3, 1, bias=use_bias, padding="same", padding_mode=pad_type))
        n = _get_norm(ndims, norm, in_f * 2)
        if n: model.append(n)
        if Act: model.append(Act)
        if doubleconv:
            model.append(Conv(in_f * 2, in_f * 2, 3, 1, bias=use_bias, padding="same", padding_mode=pad_type))
            n = _get_norm(ndims, norm, in_f * 2)
            if n: model.append(n)
            if Act: model.append(Act)

        # decoder
        full_mult = 2 ** num_downs
        for i in range(num_downs):
            self.decoder_idx.append(len(model))
            model.append(nn.Upsample(scale_factor=2, mode=interp))
            m_in = ngf * (full_mult + full_mult // 2)
            m_out = ngf * (full_mult // 2)
            model.append(Conv(m_in, m_out, 3, 1, bias=use_bias, padding="same", padding_mode=pad_type))
            n = _get_norm(ndims, norm, m_out)
            if n: model.append(n)
            if Act: model.append(Act)
            if doubleconv:
                model.append(Conv(m_out, m_out, 3, 1, bias=use_bias, padding="same", padding_mode=pad_type))
                n = _get_norm(ndims, norm, m_out)
                if n: model.append(n)
                if Act: model.append(Act)
            full_mult //= 2

        model.append(Conv(ngf * full_mult, out_ch, 3, 1, bias=use_bias, padding="same", padding_mode=pad_type))
        self.model = nn.Sequential(*model)

    def forward(self, x):
        enc_feats = []
        feat = x
        for idx, layer in enumerate(self.model):
            feat = layer(feat)
            if idx in self.decoder_idx:
                feat = torch.cat((enc_feats.pop(), feat), dim=1)
            if idx in self.encoder_idx:
                enc_feats.append(feat)
        return feat


# ── Model loading ────────────────────────────────────────────────────────

def load_anatomix(ckpt_path: str = ANATOMIX_CKPT, device: str = "cuda") -> nn.Module:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "net_G" in state:
        state = state["net_G"]
    out_ch = [v for k, v in state.items() if k.endswith(".weight")][-1].shape[0]
    norm = "batch" if any("running_mean" in k for k in state) else "instance"
    model = AnatomixUNet(ndims=3, in_ch=1, out_ch=out_ch, num_downs=4, ngf=16,
                         norm=norm, activation="lrelu", pad_type="reflect",
                         doubleconv=True, pooling="Max", interp="nearest")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


# ── Feature extraction ───────────────────────────────────────────────────

def _percentile_normalize(vol: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(vol, [0.5, 99.5])
    v = np.clip(vol, lo, hi)
    return ((v - lo) / max(hi - lo, 1e-8)).astype(np.float32)


def _extract_features(image: np.ndarray, model: nn.Module,
                      target_size: Tuple[int, int, int],
                      device: str) -> Dict[str, torch.Tensor]:
    img = _percentile_normalize(image)
    t = torch.from_numpy(img).float().to(device)[None, None]
    t = F.interpolate(t, size=target_size, mode="trilinear", align_corners=False)

    captured = {}
    def _hook(idx):
        def fn(_, __, out): captured[idx] = out.detach()
        return fn

    hooks = []
    dec_idx = model.decoder_idx
    ci = dec_idx[0] + 1
    if ci < len(model.model):
        hooks.append(model.model[ci].register_forward_hook(_hook(ci)))

    with torch.no_grad():
        model(t)
    for h in hooks:
        h.remove()

    feats = {}
    for idx, tensor in captured.items():
        s = tensor.shape[2:]
        feats[f"{s[0]}x{s[1]}x{s[2]}"] = tensor.squeeze(0)
    return feats


# ── Utilities ────────────────────────────────────────────────────────────

def _resize_vol(vol: np.ndarray, size, mode="trilinear"):
    t = torch.from_numpy(vol.astype(np.float32))[None, None]
    out = F.interpolate(t, size=size, mode=mode,
                        align_corners=False if mode == "trilinear" else None)
    return out[0, 0].numpy()


def _resize_mask(mask: np.ndarray, shape):
    return (_resize_vol(mask.astype(np.float32), shape, "nearest") > 0.5)


def _gaussian_weight(mask: np.ndarray, shape, sigma_scale=0.4):
    m = _resize_vol(mask.astype(np.float32), shape, "nearest")
    coords = np.argwhere(m > 0.5)
    if len(coords) == 0:
        return np.ones(shape, dtype=np.float32)
    centroid = coords.mean(0)
    spans = coords.max(0) - coords.min(0) + 1
    sigmas = np.clip(spans * sigma_scale, 3.0, None)
    zz, yy, xx = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    g = np.exp(-0.5 * (((zz - centroid[0]) / sigmas[0]) ** 2 +
                        ((yy - centroid[1]) / sigmas[1]) ** 2 +
                        ((xx - centroid[2]) / sigmas[2]) ** 2))
    return g.astype(np.float32)


def _minmax(t: torch.Tensor) -> torch.Tensor:
    lo, hi = t.min(), t.max()
    return torch.zeros_like(t) if hi - lo < 1e-8 else (t - lo) / (hi - lo)


def _upsample(t: torch.Tensor, size) -> torch.Tensor:
    if tuple(t.shape) == tuple(size):
        return t
    return F.interpolate(t[None, None].float(), size=size,
                         mode="trilinear", align_corners=False)[0, 0]


def _get_primary_key(feats):
    return sorted([k for k in feats if "x" in k],
                  key=lambda k: int(k.split("x")[0]))[0]


# ── Similarity methods ───────────────────────────────────────────────────

def _nps_similarity(q_feat, s_feat, s_mask, tau=0.1, max_bg=3000):
    """Dense Non-Parametric Softmax: softmax attention over all FG + subsampled
    BG support features. Output = sum of attention mass going to FG voxels."""
    C, D, H, W = q_feat.shape
    device = q_feat.device
    m = _resize_mask(s_mask, (D, H, W))

    Q = q_feat.reshape(C, -1).T
    K = s_feat.reshape(C, -1).T
    Q = Q / (Q.norm(dim=1, keepdim=True) + 1e-8)
    K = K / (K.norm(dim=1, keepdim=True) + 1e-8)

    fg_idx = torch.where(torch.from_numpy(m.reshape(-1)).to(device))[0]
    bg_idx = torch.where(~torch.from_numpy(m.reshape(-1)).to(device))[0]
    if len(fg_idx) == 0:
        return torch.zeros(D, H, W, device=device)

    if m.sum() > 50:
        m_eroded = binary_erosion(m, iterations=1)
        if m_eroded.sum() > 0:
            fg_idx = torch.where(
                torch.from_numpy(m_eroded.reshape(-1)).to(device))[0]

    n_bg = min(len(bg_idx), max_bg)
    bg_sub = bg_idx[torch.randperm(len(bg_idx), device=device)[:n_bg]]
    all_idx = torch.cat([fg_idx, bg_sub])
    n_fg = len(fg_idx)
    V = torch.zeros(len(all_idx), 1, device=device)
    V[:n_fg] = 1.0

    K_sub = K[all_idx]
    N_q = Q.shape[0]
    scores = torch.zeros(N_q, device=device)
    chunk = 2048
    for i in range(0, N_q, chunk):
        q_c = Q[i:i+chunk]
        logits = (q_c @ K_sub.T) / tau
        attn = torch.softmax(logits, dim=1)
        scores[i:i+chunk] = (attn @ V).squeeze(1)

    return scores.reshape(D, H, W)


def _sbca_similarity(q_feat, s_feat, s_mask, tau=0.1, lam=2.0, max_bg=3000):
    """Spatial-Bias Cross-Attention: dense attention with spatial proximity
    bias baked into the attention logits. No post-hoc Gaussian needed."""
    C, D, H, W = q_feat.shape
    device = q_feat.device
    m = _resize_mask(s_mask, (D, H, W))

    Q = q_feat.reshape(C, -1).T
    K = s_feat.reshape(C, -1).T
    Q = Q / (Q.norm(dim=1, keepdim=True) + 1e-8)
    K = K / (K.norm(dim=1, keepdim=True) + 1e-8)

    fg_idx = torch.where(torch.from_numpy(m.reshape(-1)).to(device))[0]
    bg_idx = torch.where(~torch.from_numpy(m.reshape(-1)).to(device))[0]
    if len(fg_idx) == 0:
        return torch.zeros(D, H, W, device=device)

    n_bg = min(len(bg_idx), max_bg)
    bg_sub = bg_idx[torch.randperm(len(bg_idx), device=device)[:n_bg]]
    all_idx = torch.cat([fg_idx, bg_sub])
    n_fg = len(fg_idx)
    V = torch.zeros(len(all_idx), 1, device=device)
    V[:n_fg] = 1.0

    zz, yy, xx = torch.meshgrid(
        torch.linspace(0, 1, D, device=device),
        torch.linspace(0, 1, H, device=device),
        torch.linspace(0, 1, W, device=device), indexing="ij")
    pos_all = torch.stack([zz.reshape(-1), yy.reshape(-1), xx.reshape(-1)], dim=1)
    pos_k = pos_all[all_idx]

    N_q = Q.shape[0]
    scores = torch.zeros(N_q, device=device)
    chunk = 1024
    for i in range(0, N_q, chunk):
        q_c = Q[i:i+chunk]
        pq = pos_all[i:i+chunk]
        feat_logits = (q_c @ K[all_idx].T) / tau
        dist_sq = torch.cdist(pq, pos_k, p=2).pow(2)
        logits = feat_logits - lam * dist_sq
        attn = torch.softmax(logits, dim=1)
        scores[i:i+chunk] = (attn @ V).squeeze(1)

    return scores.reshape(D, H, W)


def _cosine_prototype_similarity(q_feat, s_feat, s_mask, n_clusters=5):
    """Original KMeans prototype + max-cosine similarity (legacy fallback)."""
    C, D, H, W = s_feat.shape
    m = _resize_mask(s_mask, (D, H, W))
    if m.sum() > 50:
        m_eroded = binary_erosion(m, iterations=1)
        if m_eroded.sum() > 0:
            m = m_eroded
    fg = int(m.sum())
    if fg == 0:
        return torch.zeros(D, H, W, device=q_feat.device)

    vecs = s_feat.cpu().numpy().reshape(C, -1).T[m.reshape(-1)]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
    vecs = vecs / norms
    k = min(n_clusters, fg)
    if k <= 1:
        p = vecs.mean(0, keepdims=True)
        protos = (p / (np.linalg.norm(p) + 1e-8)).astype(np.float32)
    else:
        km = MiniBatchKMeans(n_clusters=k, random_state=42,
                             batch_size=min(1024, fg), n_init=3)
        km.fit(vecs)
        c = km.cluster_centers_
        protos = (c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-8)).astype(np.float32)

    q = q_feat.reshape(C, -1)
    q = q / (q.norm(dim=0, keepdim=True) + 1e-8)
    p_t = torch.from_numpy(protos).float().to(q_feat.device)
    sim = (p_t @ q).max(dim=0).values
    return sim.reshape(q_feat.shape[1], q_feat.shape[2], q_feat.shape[3])


# ── Zoom pipeline ────────────────────────────────────────────────────────

def _compute_roi(support_mask, shape_s, shape_q, target_size, gamma=0.5):
    fg = np.argwhere(support_mask > 0.5)
    if len(fg) == 0:
        return None
    ss = np.array(shape_s, dtype=np.float64)
    sq = np.array(shape_q, dtype=np.float64)
    ts = np.array(target_size, dtype=np.float64)
    b_lo, b_hi = fg.min(0).astype(np.float64), fg.max(0).astype(np.float64) + 1
    lo_n, hi_n = b_lo / ss, b_hi / ss
    span = hi_n - lo_n
    roi_lo = np.clip(lo_n - gamma * span, 0, 1)
    roi_hi = np.clip(hi_n + gamma * span, 0, 1)
    def _sl(ref):
        a = (roi_lo * ref).astype(int)
        b = np.minimum((roi_hi * ref).astype(int), ref.astype(int))
        return tuple(slice(int(x), int(y)) for x, y in zip(a, b))
    ts_lo = (roi_lo * ts).astype(int)
    ts_hi = np.minimum((roi_hi * ts).astype(int), ts.astype(int))
    ts_sl = tuple(slice(int(a), int(b)) for a, b in zip(ts_lo, ts_hi))
    ts_shape = tuple(int(b) - int(a) for a, b in zip(ts_lo, ts_hi))
    if any(d == 0 for d in ts_shape):
        return None
    return {"s_sl": _sl(ss), "q_sl": _sl(sq), "ts_sl": ts_sl, "ts_shape": ts_shape}


def _run_zoom(query_image, support_image, support_mask, model, device,
              target_size, method="nps", gamma=0.5, sigma_scale=0.4,
              temperature=3.0):
    """Zoom pass: crop ROI from support mask bbox, extract features on the
    crops at full target_size resolution, compute similarity, map back."""
    roi = _compute_roi(support_mask, support_image.shape,
                       query_image.shape, target_size, gamma)
    if roi is None:
        return None

    q_feats = _extract_features(query_image[roi["q_sl"]], model, target_size, device)
    s_feats = _extract_features(support_image[roi["s_sl"]], model, target_size, device)
    pk = _get_primary_key(q_feats)
    qf, sf = q_feats[pk], s_feats[pk]
    s_mask_crop = support_mask[roi["s_sl"]]

    if method == "nps":
        sim = _nps_similarity(qf, sf, s_mask_crop)
        gauss = _gaussian_weight(s_mask_crop, tuple(sim.shape), sigma_scale)
        gauss_t = torch.from_numpy(gauss).to(sim.device)
        sim = _minmax(sim * gauss_t)
    elif method == "sbca":
        sim = _sbca_similarity(qf, sf, s_mask_crop)
        sim = _minmax(sim)
    elif method == "cosine":
        sim = _cosine_prototype_similarity(qf, sf, s_mask_crop)
        gauss = _gaussian_weight(s_mask_crop, tuple(sim.shape), sigma_scale)
        gauss_t = torch.from_numpy(gauss).to(sim.device)
        sim = _minmax(sim * gauss_t)
    else:
        raise ValueError(f"Unknown method: {method}")

    sim_up = _upsample(sim, target_size)
    logits = (sim_up * 2 - 1) * temperature
    prob = torch.sigmoid(logits).cpu().numpy()

    prob_crop = _resize_vol(prob, roi["ts_shape"])
    out = np.zeros(target_size, np.float32)
    out[roi["ts_sl"]] = prob_crop
    return out


# ── Public API ───────────────────────────────────────────────────────────

def feature_similarity_prediction(
    query_image: np.ndarray,
    support_image: np.ndarray,
    support_mask: np.ndarray,
    model: Optional[nn.Module] = None,
    ckpt_path: str = ANATOMIX_CKPT,
    device: str = "cuda",
    target_size: Tuple[int, int, int] = (192, 192, 192),
    method: str = "nps",
    gamma: float = 0.5,
    sigma_scale: float = 0.4,
    temperature: float = 3.0,
    fg_threshold: float = 0.70,
    uncertain_range: Tuple[float, float] = (0.0, 0.5),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Feature-similarity segmentation prior via Anatomix (Zoom pipeline).

    Crops an ROI around the support mask's bounding box (with gamma padding),
    resizes both crops to target_size, computes dense feature similarity in
    that zoomed view, and maps the probability back to the full query space.

    Three similarity methods are available:
      - "nps"    (default): Dense Non-Parametric Softmax + Gaussian prior.
                            Best overall across diverse organ/modality pairs.
      - "sbca":             Spatial-Bias Cross-Attention (spatial proximity
                            bias in attention logits, no post-hoc Gaussian).
                            Stronger on difficult cross-modal cases.
      - "cosine":           KMeans prototypes + max-cosine + Gaussian prior.
                            Legacy fallback.

    Args:
        query_image:   [D, H, W] query volume.
        support_image: [D, H, W] support volume.
        support_mask:  [D, H, W] binary organ mask on the support.
        model:         Pre-loaded Anatomix model (loaded if None).
        ckpt_path:     Path to anatomix.pth (used when model is None).
        device:        CUDA device string.
        target_size:   Internal processing resolution.
        method:        Similarity method: "nps" | "sbca" | "cosine".
        gamma:         ROI padding fraction (0.5 = 50% of organ bbox span).
        sigma_scale:   Gaussian sigma as fraction of organ span (nps/cosine).
        temperature:   Sigmoid temperature for probability conversion.
        fg_threshold:  Probability threshold for foreground mask.
        uncertain_range: (lo, hi) band for uncertain / negative-prompt mask:
            lo < prob <= hi. Default (0, 0.5]: low-probability voxels; (0.5, fg_threshold]
            is left unassigned as neither hard fg nor sampled negative.

    Returns:
        probabilities: [D, H, W] soft probability map in original query space.
        fg_mask:       [D, H, W] boolean high-confidence foreground.
        uncertain_mask:[D, H, W] boolean borderline / negative-prompt region.
    """
    if model is None:
        model = load_anatomix(ckpt_path, device)

    prob_ts = _run_zoom(query_image, support_image, support_mask,
                        model, device, target_size, method=method,
                        gamma=gamma, sigma_scale=sigma_scale,
                        temperature=temperature)

    if prob_ts is None:
        prob_ts = np.zeros(target_size, np.float32)

    orig_shape = query_image.shape
    probabilities = _resize_vol(prob_ts, orig_shape)

    fg_mask = probabilities > fg_threshold
    uncertain_mask = ((probabilities > uncertain_range[0]) &
                      (probabilities <= uncertain_range[1]))

    return probabilities, fg_mask, uncertain_mask


# ── Quick test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    DATASETS = "/playpen-raid1/soumitri/autoprompt3dmedseg/datasets_npz"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_anatomix(ANATOMIX_CKPT, device)

    pairs = [
        ("BTCV/0002.npz", 6, "BTCV/0001.npz", 6, "intra_BTCV_liver"),
        ("MSD_LeftAtrium/la_004.npz", 1, "MSD_LeftAtrium/la_003.npz", 1, "intra_MSD_LA"),
        ("BTCV/0001.npz", 1, "MSD_Spleen/spleen_2.npz", 1, "cross_BTCV_MSD_spleen"),
        ("CHAOS_T1/1.npz", 4, "BTCV/0001.npz", 1, "cross_modal_spleen"),
    ]

    for method in ["nps", "sbca"]:
        print(f"\n=== Method: {method} ===")
        for q_f, q_c, s_f, s_c, tag in pairs:
            q = np.load(os.path.join(DATASETS, q_f), allow_pickle=True)
            s = np.load(os.path.join(DATASETS, s_f), allow_pickle=True)
            q_img, q_gt = q["imgs"].astype(np.float32), (q["gts"] == q_c).astype(np.uint8)
            s_img, s_mask = s["imgs"].astype(np.float32), (s["gts"] == s_c).astype(np.uint8)

            probs, fg, unc = feature_similarity_prediction(
                q_img, s_img, s_mask, model=model, device=device, method=method)

            inter = 2 * ((fg > 0) & (q_gt > 0)).sum()
            dice = inter / (fg.sum() + q_gt.sum() + 1e-8)
            print(f"  [{tag}]  fg={int(fg.sum())}  unc={int(unc.sum())}  Dice(fg@0.70)={dice:.4f}")
