"""Unit tests for single-variable cv3_s0_mode='std' ablation (DW+PW vs Conv3x3 in cv3_s0)."""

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

from src.models.detection.YOLO.common import BaseConv  # noqa: E402
from trainer import build_config, build_model  # noqa: E402


def test_cls_s0_std_structure_backward_and_onnx(tmp_path: Path) -> None:
    cfg_a = build_config("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42")
    cfg_s = build_config("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_s0std_seed42")
    assert cfg_s["model"]["params"]["cls_s0_mode"] == "std"

    m_a = build_model(cfg_a, nc=1).eval()
    m_s = build_model(cfg_s, nc=1).eval()

    # Only cv3[0][0] changes to a single standard Conv3x3(64->128); cv3_s1 & cv2 stay identical
    assert m_a.detect.cls_s0_mode == "dw"
    assert m_s.detect.cls_s0_mode == "std"
    s0 = m_s.detect.cv3[0][0]
    assert isinstance(s0, BaseConv)
    assert s0.block[0].in_channels == 64
    assert s0.block[0].out_channels == 128
    assert s0.block[0].kernel_size == (3, 3)
    assert s0.block[0].groups == 1
    assert sum(p.numel() for p in m_s.detect.cv2.parameters()) == sum(p.numel() for p in m_a.detect.cv2.parameters())
    assert sum(p.numel() for p in m_s.detect.cv3[0][1].parameters()) == sum(
        p.numel() for p in m_a.detect.cv3[0][1].parameters()
    )

    # Train forward + backward
    m_s.train()
    raw = m_s(torch.rand(1, 3, 160, 160))
    (raw["scores"].sum() + raw["boxes"].sum()).backward()
    assert s0.block[0].weight.grad is not None and torch.isfinite(s0.block[0].weight.grad).all()
    m_s.eval()

    onnx = pytest.importorskip("onnx")
    from export import DecodeOnly, export_onnx

    out_a = tmp_path / "a.onnx"
    out_s = tmp_path / "s0std.onnx"
    assert export_onnx(DecodeOnly(m_a), torch.rand(1, 3, 640, 640), out_a, opset=17)["checker"] == "ok"
    assert export_onnx(DecodeOnly(m_s), torch.rand(1, 3, 640, 640), out_s, opset=17)["checker"] == "ok"
    real_a = sum(1 for n in onnx.load(str(out_a)).graph.node if n.op_type != "Identity")
    real_s = sum(1 for n in onnx.load(str(out_s)).graph.node if n.op_type != "Identity")
    assert real_s < real_a, f"Expected fewer non-Identity ONNX nodes ({real_s} vs {real_a})"
