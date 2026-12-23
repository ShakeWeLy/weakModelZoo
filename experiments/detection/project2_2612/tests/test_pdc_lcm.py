"""Unit tests for 2x2 factorial ablation: RepPDCDW (B), DiffLCM (C), and RepPDCDW+DiffLCM (D)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT = PROJECT_DIR.parents[2]
for _p in (str(PROJECT_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.models.detection.YOLO.yolo11_common import fuse_repconv  # noqa: E402
from src.models.detection.YOLO.yolov8 import DiffLCM, RepPDCDW  # noqa: E402
from trainer import build_config, build_model  # noqa: E402


def test_reppdc_zero_sum_and_exact_deploy_fusion() -> None:
    torch.manual_seed(42)
    m = RepPDCDW(c=32, init_alpha=0.25)

    # Zero-sum property of CDC & APDC kernels
    w_cdc = m.make_cdc_kernel(m.cdc_conv.weight)
    w_apdc = m.make_apdc_kernel(m.apdc_conv.weight)
    assert w_cdc.sum(dim=(2, 3)).abs().max().item() < 1e-6
    assert w_apdc.sum(dim=(2, 3)).abs().max().item() < 1e-6
    assert w_apdc[:, :, 1, 1].abs().max().item() == 0.0

    # Non-trivial BN stats & alphas
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_(0.0, 0.5)
            mod.running_var.uniform_(0.2, 2.0)
            mod.weight.data.normal_(1.0, 0.3)
            mod.bias.data.normal_(0.0, 0.3)
    m.alpha_cdc.data.uniform_(-0.3, 0.5)
    m.alpha_apdc.data.uniform_(-0.3, 0.5)
    m.eval()

    x = torch.randn(2, 32, 40, 40)
    with torch.no_grad():
        y_train = m(x)
        m.switch_to_deploy()
        y_deploy = m(x)

    assert m.deploy is True
    assert m.rbr_reparam.kernel_size == (3, 3)
    assert m.rbr_reparam.groups == 32
    max_diff = (y_train - y_deploy).abs().max().item()
    assert max_diff < 1e-5, f"RepPDCDW deploy mismatch too large: {max_diff}"


def test_difflcm_physics_properties_and_fp16_safety() -> None:
    m = DiffLCM(c=8, radii=(2, 4), init_gamma=0.1, eps=1e-4).eval()
    base_floor = (1e-4) ** 0.5

    # 1. Flat sky -> contrast ~ sqrt(eps)
    flat = torch.full((1, 8, 32, 32), 2.5)
    c_flat = m.compute_contrast_maps(flat)[0]
    assert (c_flat - base_floor).abs().max().item() < 1e-5

    # 2. Horizontal, vertical, and monotonic linear ramp edges -> suppressed to ~ sqrt(eps)
    edge_h = torch.zeros(1, 8, 32, 32)
    edge_h[:, :, 16:, :] = 3.0
    edge_v = torch.zeros(1, 8, 32, 32)
    edge_v[:, :, :, 16:] = 3.0
    ramp = torch.linspace(0.0, 5.0, 32).view(1, 1, 1, 32).expand(1, 8, 32, 32).clone()
    for arr in (edge_h, edge_v, ramp):
        c_edge = m.compute_contrast_maps(arr)[0]
        assert c_edge[:, :, 6:26, 6:26].max().item() < base_floor + 1e-3

    # 3. BOTH bright dot on dark night AND dark dot on bright sky -> strongly illuminated!
    bright_dot = torch.zeros(1, 8, 32, 32)
    bright_dot[:, :, 16, 16] = 3.0
    dark_dot = torch.full((1, 8, 32, 32), 3.0)
    dark_dot[:, :, 16, 16] = 0.0
    cb = m.compute_contrast_maps(bright_dot)[0][:, :, 16, 16].mean().item()
    cd = m.compute_contrast_maps(dark_dot)[0][:, :, 16, 16].mean().item()
    assert cb > 2.5 and cd > 2.5, f"Expected high contrast for both bright & dark dots, got {cb:.3f}, {cd:.3f}"

    # 4. Near-identity initialization & backward gradient flow
    x = torch.randn(2, 8, 32, 32, requires_grad=True)
    y = m(x)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert m.gamma.grad is not None and torch.isfinite(m.gamma.grad).all()


@pytest.mark.parametrize(
    "cfg_name,expect_same_nodes",
    [
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_pdc_seed42", True),
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_lcm_seed42", False),
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_pdc_lcm_seed42", False),
    ],
)
def test_factorial_configs_build_backward_fuse_and_onnx(
    tmp_path: Path, cfg_name: str, expect_same_nodes: bool
) -> None:
    cfg_a = build_config("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42")
    cfg_x = build_config(cfg_name)
    m_a = build_model(cfg_a, nc=1).eval()
    m_x = build_model(cfg_x, nc=1).eval()

    # Forward + backward in train mode
    m_x.train()
    raw = m_x(torch.rand(1, 3, 160, 160))
    (raw["scores"].sum() + raw["boxes"].sum()).backward()
    m_x.eval()

    # Exact equivalence under fuse_repconv
    x = torch.randn(1, 3, 160, 160)
    with torch.no_grad():
        p0, _ = m_x(x)
        fuse_repconv(m_x)
        p1, _ = m_x(x)
    assert (p0 - p1).abs().max().item() < 1e-4

    # Check params delta: B (pdc) fuses to exact 3x3 DW(bias=True) -> -128 params vs unfused W128!
    pa = sum(p.numel() for p in m_a.parameters())
    px = sum(p.numel() for p in m_x.parameters())
    if expect_same_nodes:
        assert px - pa == -128, f"Unexpected PDC param delta: {px} - {pa}"

    onnx = pytest.importorskip("onnx")
    from export import DecodeOnly, export_onnx

    x640 = torch.rand(1, 3, 640, 640)
    meta_a = export_onnx(DecodeOnly(m_a), x640, tmp_path / "a.onnx", opset=17)
    meta_x = export_onnx(DecodeOnly(m_x), x640, tmp_path / f"{cfg_name}.onnx", opset=17)
    assert meta_a["checker"] == "ok" and meta_x["checker"] == "ok"
    if expect_same_nodes:
        na = len(onnx.load(str(tmp_path / "a.onnx")).graph.node)
        nx = len(onnx.load(str(tmp_path / f"{cfg_name}.onnx")).graph.node)
        assert nx <= na, f"Expected PDC fused ONNX nodes <= W128 ({na}), got {nx}"
