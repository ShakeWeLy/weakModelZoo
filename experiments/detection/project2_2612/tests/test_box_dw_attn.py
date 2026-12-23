"""Unit tests for lightweight cv2 box_mode variants: dw (F), dw_ca (G), dw_sk (H), dw_rep (I)."""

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
from src.models.detection.YOLO.yolov8 import SKBoxDW  # noqa: E402
from trainer import build_config, build_model  # noqa: E402


def test_skboxdw_forward_backward_and_softmax() -> None:
    m = SKBoxDW(c=64)
    x = torch.randn(2, 64, 40, 40, requires_grad=True)
    y = m(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert m.fc2.weight.grad is not None and torch.isfinite(m.fc2.weight.grad).all()


@pytest.mark.parametrize(
    "cfg_name,is_rep",
    [
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_seed42", False),
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_ca_seed42", False),
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_sk_seed42", False),
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_seed42", True),
    ],
)
def test_boxdw_variants_build_backward_fuse_and_onnx(tmp_path: Path, cfg_name: str, is_rep: bool) -> None:
    cfg = build_config(cfg_name)
    m = build_model(cfg, nc=1).eval()

    # Train forward + backward
    m.train()
    raw = m(torch.rand(1, 3, 160, 160))
    (raw["scores"].sum() + raw["boxes"].sum()).backward()
    m.eval()

    # Fusion equivalence check
    x = torch.randn(1, 3, 160, 160)
    with torch.no_grad():
        p0, _ = m(x)
        fuse_repconv(m)
        p1, _ = m(x)
    assert (p0 - p1).abs().max().item() < 1e-4

    if is_rep:
        # Both cv2 RepPDCDW blocks must fold into single 3x3 DWConv
        assert m.detect.cv2[0][0][0].deploy is True
        assert m.detect.cv2[0][1][0].deploy is True
        assert m.detect.cv2[0][0][0].rbr_reparam.kernel_size == (3, 3)

    onnx = pytest.importorskip("onnx")
    from export import DecodeOnly, export_onnx

    out = tmp_path / f"{cfg_name}.onnx"
    meta = export_onnx(DecodeOnly(m), torch.rand(1, 3, 640, 640), out, opset=17)
    assert meta["checker"] == "ok"
    assert len(onnx.load(str(out)).graph.node) > 0
