"""
Per-layer attention statistics from VGGT4D's global-attention q/k (for the Week 3 layer-wise study).

VGGT4D's dynamic score (vggt4d/masks/dynamic_mask.py, extract_dyn_map) combines five terms, each a
statistic of ref-to-source attention over a FIXED band of global layers, then min-max normalises
each one per frame:

    mean1 = mean  q_ref . q_src   layers 3-7      var1 = spatial std  q_ref . q_src   layers 18-19
    mean2 = mean  q_ref . q_src   layers 17-21    mean3 = mean        k_ref . k_src   layer 0
    var3  = spatial std  q_ref . k_src   layer 0
    dyn   = (1-mean1)(1-var1) mean2 (1-mean3) var3

That hides which layers respond to motion vs degradation. Here we compute the same statistics for
EVERY global layer separately and keep them raw (no min-max), so the layer bands can be re-chosen
and the scale compared between clean and degraded runs.

Definitions (match VGGT4D exactly when averaged over its layer bands; see tests/test_vggt4d_layers.py):
    for ref frame r, source frames src = r + {-6,-4,-2,2,4,6} inside [0, S), layer l,
    A_xy[src, head, i, j] = x_ref[l, head, i] . y_src[src, l, head, j]       (i: ref token, j: src token)
    mean_xy[l, i] = mean over (head, src, j) of A_xy
    std_xy[l, i]  = std over j of ( mean over (head, src) of A_xy )          (torch.std, unbiased)

Outputs (all (S, L, h_tok, w_tok) float32, L = number of global layers, 24 for VGGT):
    layer_qq_mean, layer_qq_std, layer_kk_mean, layer_kk_std, layer_qk_mean, layer_qk_std
plus vggt4d_terms(): VGGT4D's five terms, raw, (S, h_tok, w_tok): term_mean1 ... term_var3.

Note: VGGT4D's spatial-std statistic ("var") is a std over SOURCE tokens j for each ref token i.
"""
import numpy as np

WINDOW = (-6, -4, -2, 2, 4, 6)          # VGGT4D's source-frame offsets
PAIRS = ("qq", "kk", "qk")               # (ref side, source side): q.q, k.k, q.k
STATS = ("mean", "std")

# VGGT4D's own layer bands (for reproducing its terms from the per-layer stats)
VGGT4D_TERMS = {
    "mean1": ("qq", "mean", range(3, 8)),
    "var1": ("qq", "std", range(18, 20)),
    "mean2": ("qq", "mean", range(17, 22)),
    "mean3": ("kk", "mean", range(0, 1)),
    "var3": ("qk", "std", range(0, 1)),
}


def source_ids(ref_id, n_img, window=WINDOW):
    return [ref_id + w for w in window if 0 <= ref_id + w < n_img]


def layer_attention_stats(global_q, global_k, h_tok, w_tok, device=None, window=WINDOW):
    """global_q / global_k: (S, L, heads, n_tok, c) patch tokens only (organize_qk_dict's
    global_tok_q / global_tok_k). Returns {f"layer_{pair}_{stat}": (S, L, h_tok, w_tok) float32}.

    Works one (ref frame, layer) at a time so peak memory is n_src * heads * n_tok^2 floats
    (~0.7 GB for 6 sources, 16 heads, 37x37 tokens).
    """
    import torch
    S, L, _, n_tok, _ = global_q.shape
    assert n_tok == h_tok * w_tok, f"n_tok={n_tok} != {h_tok}x{w_tok}"
    device = device or global_q.device
    out = {f"layer_{p}_{s}": np.zeros((S, L, h_tok, w_tok), np.float32) for p in PAIRS for s in STATS}
    side = {"q": global_q, "k": global_k}

    with torch.no_grad():
        for r in range(S):
            src = source_ids(r, S, window)
            if not src:                     # a 1-frame sequence has no sources
                continue
            for layer in range(L):
                for p in PAIRS:
                    ref = side[p[0]][r, layer].to(device).float()          # (heads, n_tok, c)
                    srcs = side[p[1]][src, layer].to(device).float()       # (n_src, heads, n_tok, c)
                    A = ref.unsqueeze(0) @ srcs.transpose(-2, -1)          # (n_src, heads, n_tok_ref, n_tok_src)
                    mean = A.mean(dim=(0, 1, 3))                           # (n_tok_ref,)
                    std = A.mean(dim=(0, 1)).std(dim=-1)                   # (n_tok_ref,)
                    out[f"layer_{p}_mean"][r, layer] = mean.reshape(h_tok, w_tok).cpu().numpy()
                    out[f"layer_{p}_std"][r, layer] = std.reshape(h_tok, w_tok).cpu().numpy()
                    del A
    return out


def minmax(x, axes=(-2, -1)):
    """Per-frame min-max to [0,1], as VGGT4D does for each term (x: (S, h, w))."""
    lo = x.min(axis=axes, keepdims=True)
    hi = x.max(axis=axes, keepdims=True)
    return (x - lo) / (hi - lo + 1e-6)


def vggt4d_terms(global_q, global_k, h_tok, w_tok, device=None, window=WINDOW):
    """VGGT4D's five terms EXACTLY as extract_dyn_map computes them, but raw (before its per-frame
    min-max). Returns {"term_mean1": (S, h_tok, w_tok) float32, ...}.

    (Means could be read off the per-layer stats by averaging over the band; the std terms cannot
    when the band has more than one layer - var1 is the std of the band average - so compute directly.)
    """
    import torch
    S = global_q.shape[0]
    side = {"q": global_q, "k": global_k}
    out = {f"term_{n}": np.zeros((S, h_tok, w_tok), np.float32) for n in VGGT4D_TERMS}
    device = device or global_q.device
    with torch.no_grad():
        for r in range(S):
            src = source_ids(r, S, window)
            if not src:
                continue
            for name, (p, s, layers) in VGGT4D_TERMS.items():
                layers = list(layers)
                ref = side[p[0]][r][layers].to(device).float()            # (nl, heads, n_tok, c)
                srcs = side[p[1]][src][:, layers].to(device).float()      # (n_src, nl, heads, n_tok, c)
                A = ref.unsqueeze(0) @ srcs.transpose(-2, -1)             # (n_src, nl, heads, n_tok, n_tok)
                v = A.mean(dim=(0, 1, 2, 4)) if s == "mean" else A.mean(dim=(0, 1, 2)).std(dim=-1)
                out[f"term_{name}"][r] = v.reshape(h_tok, w_tok).cpu().numpy()
                del A
    return out


def vggt4d_dyn_map(terms):
    """VGGT4D's combination of the min-max-normalised terms, itself min-max-normalised per frame."""
    t = {k.replace("term_", ""): minmax(v) for k, v in terms.items()}
    dyn = (1 - t["mean1"]) * (1 - t["var1"]) * t["mean2"] * (1 - t["mean3"]) * t["var3"]
    return minmax(dyn)
