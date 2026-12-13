"""run/vggt4d_layers.py against a line-for-line copy of VGGT4D's extract_dyn_map terms
(vggt4d/masks/dynamic_mask.py @ c7af95a, minus their per-frame min-max)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
einops = pytest.importorskip("einops")

from run.vggt4d_layers import (VGGT4D_TERMS, layer_attention_stats, minmax,  # noqa: E402
                               vggt4d_dyn_map, vggt4d_terms)

S, L, HEADS, H, W, C = 9, 24, 2, 3, 4, 8


def _qk(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(S, L, HEADS, H * W, C, generator=g),
            torch.randn(S, L, HEADS, H * W, C, generator=g))


def _vggt4d_term(ref_id, gq, gk, layers, pair, stat):
    """VGGT4D's extract_*_map body, without the final min-max."""
    window = torch.tensor([-6, -4, -2, 2, 4, 6])
    src_ids = ref_id + window
    src_ids = src_ids[(src_ids >= 0) & (src_ids < gq.shape[0])]
    layer_ids = torch.tensor(list(layers))
    side = {"q": gq, "k": gk}
    ref = side[pair[0]][ref_id].unsqueeze(0)[:, layer_ids]
    src = side[pair[1]][src_ids][:, layer_ids]
    attn = ref @ src.transpose(-2, -1)
    attn = einops.rearrange(attn, "n_img n_layer n_head (n_h n_w) n_tok -> n_h n_w (n_layer n_head) n_img n_tok",
                            n_h=H, n_w=W)
    return attn.mean(dim=(2, 3, 4)) if stat == "mean" else attn.mean(dim=(2, 3)).std(dim=-1)


def test_terms_match_vggt4d():
    gq, gk = _qk()
    terms = vggt4d_terms(gq, gk, H, W)
    for name, (pair, stat, layers) in VGGT4D_TERMS.items():
        for r in range(S):
            ref = _vggt4d_term(r, gq, gk, layers, pair, stat).numpy()
            np.testing.assert_allclose(terms[f"term_{name}"][r], ref, rtol=1e-5, atol=1e-5)


def test_per_layer_stats_match_single_layer_bands():
    gq, gk = _qk(1)
    stats = layer_attention_stats(gq, gk, H, W)
    assert stats["layer_qq_mean"].shape == (S, L, H, W)
    for pair in ("qq", "kk", "qk"):
        for stat in ("mean", "std"):
            for layer in (0, 7, 23):
                for r in (0, 4, S - 1):
                    ref = _vggt4d_term(r, gq, gk, [layer], pair, stat).numpy()
                    np.testing.assert_allclose(stats[f"layer_{pair}_{stat}"][r, layer], ref,
                                               rtol=1e-5, atol=1e-5)


def test_band_means_are_layer_averages():
    gq, gk = _qk(2)
    stats = layer_attention_stats(gq, gk, H, W)
    terms = vggt4d_terms(gq, gk, H, W)
    np.testing.assert_allclose(stats["layer_qq_mean"][:, 3:8].mean(1), terms["term_mean1"], rtol=1e-5, atol=1e-5)


def test_dyn_map_in_unit_range():
    gq, gk = _qk(3)
    dyn = vggt4d_dyn_map(vggt4d_terms(gq, gk, H, W))
    assert dyn.shape == (S, H, W)
    assert dyn.min() >= 0 and dyn.max() <= 1
    np.testing.assert_allclose(minmax(dyn).max(axis=(1, 2)), 1, atol=1e-4)
