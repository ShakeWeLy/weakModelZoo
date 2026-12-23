"""Unit tests for RepCtxDW algebraic fusion, W128 integration, and ONNX node parity."""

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

from src.models.detection.YOLO.yolo11 import YOLO11  # noqa: E402
from src.models.detection.YOLO.yolo11_common import fuse_repconv  # noqa: E402
from src.models.detection.YOLO.yolov8 import RepCtxDW  # noqa: E402
from trainer import build_config, build_model  # noqa: E402


def test_repctx_dw_exact_reparam_equivalence() -> None:
    torch.manual_seed(0)
    m = RepCtxDW(c=32, init_alpha=0.15, dilation=2, strip_k=5)
    # Populate non-trivial weights, BN running stats, and alpha scalars
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_(0.0, 0.5)
            mod.running_var.uniform_(0.2, 2.0)
            mod.weight.data.normal_(1.0, 0.3)
            mod.bias.data.normal_(0.0, 0.3)
    m.alpha_d.data.uniform_(-0.3, 0.5)
    m.alpha_s.data.uniform_(-0.3, 0.5)
    m.eval()

    x = torch.randn(2, 32, 40, 40)
    with torch.no_grad():
        y_train = m(x)
        m.switch_to_deploy()
        y_deploy = m(x)

    assert m.deploy is True
    assert isinstance(m.rbr_reparam, torch.nn.Conv2d)
    assert m.rbr_reparam.kernel_size == (5, 5)
    assert m.rbr_reparam.groups == 32
    max_diff = (y_train - y_deploy).abs().max().item()
    assert max_diff < 1e-5, f"RepCtxDW deploy mismatch too large: {max_diff}"


def test_repctx_w128_config_param_delta_and_onnx_nodes(tmp_path: Path) -> None:
    cfg_plain = build_config("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42")
    cfg_rep = build_config("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_repctx_seed42")

    m_plain = build_model(cfg_plain, nc=1).eval()
    m_rep = build_model(cfg_rep, nc=1).eval()

    # Check backward works in training mode
    m_rep.train()
    x_tr = torch.rand(1, 3, 160, 160)
    raw = m_rep(x_tr)
    loss = raw["scores"].sum() + raw["boxes"].sum()
    loss.backward()
    m_rep.eval()

    # Check full-model fuse_repconv output equivalence
    x = torch.randn(1, 3, 160, 160)
    with torch.no_grad():
        pred_before, _ = m_rep(x)
        fuse_repconv(m_rep)
        pred_after, _ = m_rep(x)
    assert (pred_before - pred_after).abs().max().item() < 1e-4

    # Deployed parameter delta vs plain W128: exact +128*(25-9) = +2048 params!
    p_plain = sum(p.numel() for p in m_plain.parameters())
    p_rep_deploy = sum(p.numel() for p in m_rep.parameters())
    # Wait: plain W128 keeps BN unfused in PyTorch (256 extra params for that DWConv BN);
    # accounting for bias=True vs BN(weight+bias), Conv(128*25+128)=3328 vs Conv+BN(128*9+128+128)=1408 -> delta=+1920!
    assert p_rep_deploy - p_plain == 1920, f"Unexpected param delta: {p_rep_deploy} - {p_plain}"

    onnx = pytest.importorskip("onnx")
    from export import DecodeOnly, export_onnx

    x640 = torch.rand(1, 3, 640, 640)
    meta_plain = export_onnx(DecodeOnly(m_plain), x640, tmp_path / "w128.onnx", opset=17)
    meta_rep = export_onnx(DecodeOnly(m_rep), x640, tmp_path / "repctx.onnx", opset=17)
    assert meta_plain["checker"] == "ok" and meta_rep["checker"] == "ok"
    n_plain = len(onnx.load(str(tmp_path / "w128.onnx")).graph.node)
    n_rep = len(onnx.load(str(tmp_path / "repctx.onnx")).graph.node)
    assert n_rep <= n_plain, f"Expected RepCtx fused ONNX nodes <= plain W128 ({n_plain}), got {n_rep}"
