"""Unit tests for Group E: training-stage SET-HBS 2D-FFT background high-frequency smoothing."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT = PROJECT_DIR.parents[2]
for _p in (str(PROJECT_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from trainer import build_config, build_model  # noqa: E402
from trainer.trainer import apply_set_hbs_batch  # noqa: E402


def _hf_energy(patch: torch.Tensor) -> float:
    """Simple spatial gradient energy proxy for high-frequency clutter."""
    dx = (patch[:, :, :, 1:] - patch[:, :, :, :-1]).abs().mean().item()
    dy = (patch[:, :, 1:, :] - patch[:, :, :-1, :]).abs().mean().item()
    return dx + dy


def test_set_hbs_suppresses_bg_hf_and_preserves_fg() -> None:
    torch.manual_seed(0)
    h = w = 160
    # High-frequency checkerboard background across full image + crisp drone patch at center
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    bg = ((yy + xx) % 2).float()
    imgs = bg.view(1, 1, h, w).expand(2, 3, h, w).clone()
    imgs[:, :, 76:84, 76:84] = 0.0
    imgs[:, :, 78:82, 78:82] = 1.0
    targets = torch.tensor([[0.0, 0.0, 0.5, 0.5, 0.05, 0.05], [1.0, 0.0, 0.5, 0.5, 0.05, 0.05]])

    out = apply_set_hbs_batch(imgs, targets, prob=1.0, rhos=(0.20,), beta_min=0.70, beta_max=0.70)
    assert out.shape == imgs.shape
    assert torch.isfinite(out).all()
    assert out.min().item() >= 0.0 and out.max().item() <= 1.0

    # Background far from GT box loses substantial high-frequency energy
    hf_bg_before = _hf_energy(imgs[:, :, :32, :32])
    hf_bg_after = _hf_energy(out[:, :, :32, :32])
    assert hf_bg_after < hf_bg_before * 0.6, f"Expected BG HF drop, got {hf_bg_before:.3f} -> {hf_bg_after:.3f}"

    # Foreground drone region remains completely sharp and untouched
    fg_diff = (out[:, :, 74:86, 74:86] - imgs[:, :, 74:86, 74:86]).abs().max().item()
    assert fg_diff < 1e-4, f"Expected FG untouched, max diff={fg_diff}"

    # Empty targets batch should safely smooth background without crashing
    out_empty = apply_set_hbs_batch(imgs, torch.zeros((0, 6)), prob=1.0, rhos=(0.25,), beta_min=0.5, beta_max=0.5)
    assert torch.isfinite(out_empty).all()
    assert _hf_energy(out_empty) < _hf_energy(imgs)


def test_set_hbs_config_exact_zero_arch_overhead() -> None:
    cfg_a = build_config("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42")
    cfg_e = build_config("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_set_hbs_seed42")
    assert cfg_e["train"]["set_hbs_prob"] == 0.5
    assert cfg_e["train"]["set_hbs_close_epochs"] == 10
    ma = build_model(cfg_a, nc=1).eval()
    me = build_model(cfg_e, nc=1).eval()
    assert sum(p.numel() for p in ma.parameters()) == sum(p.numel() for p in me.parameters())
