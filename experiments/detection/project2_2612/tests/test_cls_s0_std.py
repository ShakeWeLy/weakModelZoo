"""Unit tests for the 4-way cv3_s0 ablation: dw (baseline), std (Conv3x3), dw_res, dw_lin."""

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
from src.models.detection.YOLO.yolov8 import DWResBlock  # noqa: E402
from trainer import build_config, build_model  # noqa: E402


@pytest.mark.parametrize(
    "cfg_name,expected_mode",
    [
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_s0std_seed42", "std"),
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_s0dwres_seed42", "dw_res"),
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_s0dwlin_seed42", "dw_lin"),
    ],
)
def test_cls_s0_variants_structure_backward_and_onnx(
    tmp_path: Path,
    cfg_name: str,
    expected_mode: str,
) -> None:
    cfg_a = build_config("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42")
    cfg_v = build_config(cfg_name)
    assert cfg_v["model"]["params"]["cls_s0_mode"] == expected_mode

    m_a = build_model(cfg_a, nc=1).eval()
    m_v = build_model(cfg_v, nc=1).eval()
    assert m_a.detect.cls_s0_mode == "dw"
    assert m_v.detect.cls_s0_mode == expected_mode

    # cv2 & cv3_s1 must remain strictly identical to Baseline A
    assert sum(p.numel() for p in m_v.detect.cv2.parameters()) == sum(p.numel() for p in m_a.detect.cv2.parameters())
    assert sum(p.numel() for p in m_v.detect.cv3[0][1].parameters()) == sum(
        p.numel() for p in m_a.detect.cv3[0][1].parameters()
    )

    s0 = m_v.detect.cv3[0][0]
    p_a = sum(p.numel() for p in m_a.parameters())
    p_v = sum(p.numel() for p in m_v.parameters())
    if expected_mode == "std":
        assert isinstance(s0, BaseConv)
        assert s0.block[0].in_channels == 64 and s0.block[0].out_channels == 128
        assert s0.block[0].kernel_size == (3, 3) and s0.block[0].groups == 1
        assert p_v > p_a
    elif expected_mode == "dw_res":
        assert isinstance(s0[0], DWResBlock)
        assert p_v == p_a
    elif expected_mode == "dw_lin":
        assert isinstance(s0[0], BaseConv)
        assert len(s0[0].block) == 2  # Conv + BN, NO SiLU between DW and PW
        assert s0[0].block[0].groups == 64
        assert p_v == p_a

    # Train forward + backward
    m_v.train()
    raw = m_v(torch.rand(1, 3, 160, 160))
    (raw["scores"].sum() + raw["boxes"].sum()).backward()
    for name, p in s0.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    m_v.eval()

    onnx = pytest.importorskip("onnx")
    from export import DecodeOnly, export_onnx

    out_a = tmp_path / "a.onnx"
    out_v = tmp_path / f"{expected_mode}.onnx"
    assert export_onnx(DecodeOnly(m_a), torch.rand(1, 3, 640, 640), out_a, opset=17)["checker"] == "ok"
    assert export_onnx(DecodeOnly(m_v), torch.rand(1, 3, 640, 640), out_v, opset=17)["checker"] == "ok"
    real_a = sum(1 for n in onnx.load(str(out_a)).graph.node if n.op_type != "Identity")
    real_v = sum(1 for n in onnx.load(str(out_v)).graph.node if n.op_type != "Identity")
    if expected_mode in ("std", "dw_lin"):
        assert real_v < real_a, f"{expected_mode}: expected fewer real nodes ({real_v} vs {real_a})"
    elif expected_mode == "dw_res":
        assert real_v == real_a + 1, f"dw_res: expected +1 Add node ({real_v} vs {real_a})"
