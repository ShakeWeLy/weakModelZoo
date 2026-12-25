"""Unit tests for Group J: cv2/cv3 shared W128 DW trunk (box_mode='dw_shared')."""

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
from src.models.detection.YOLO.yolov8 import RepPDCDW  # noqa: E402
from trainer import build_config, build_model  # noqa: E402


def test_group_j_shared_trunk_structure_backward_cost_and_onnx(tmp_path: Path) -> None:
    cfg = build_config("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_cv23_shared_seed42")
    assert cfg["model"]["params"]["box_mode"] == "dw_shared"
    assert cfg["model"]["params"]["cls_min_ch"] == 128

    m = build_model(cfg, nc=1).eval()
    assert m.detect.cv_share is not None
    assert len(m.detect.cv_share) == 1
    assert len(m.detect.cv2[0]) == 1 and m.detect.cv2[0][0].in_channels == 128 and m.detect.cv2[0][0].out_channels == 64
    assert len(m.detect.cv3[0]) == 1 and m.detect.cv3[0][0].in_channels == 128 and m.detect.cv3[0][0].out_channels == 1
    assert torch.allclose(m.detect.cv2[0][0].bias, torch.ones_like(m.detect.cv2[0][0].bias))

    # Forward & backward (verify both box and cls gradients flow into shared trunk)
    m.train()
    raw = m(torch.rand(1, 3, 160, 160))
    (raw["scores"].sum() + raw["boxes"].sum()).backward()
    for name, p in m.detect.cv_share[0].named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    m.eval()

    # Check analyze_cost recognizes detect.cv_share
    from analyze_cost import _resolve_target_specs

    specs = _resolve_target_specs(m, "full")
    assert any(path == "detect.cv_share" for _, path, _, _ in specs)

    # Check strict parameter & ONNX export sanity
    base_cfg = build_config("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_seed42")
    m_base = build_model(base_cfg, nc=1).eval()
    assert sum(p.numel() for p in m.parameters()) < sum(p.numel() for p in m_base.parameters())

    onnx = pytest.importorskip("onnx")
    from export import DecodeOnly, export_onnx

    out = tmp_path / "group_j_cv23_shared.onnx"
    meta = export_onnx(DecodeOnly(m), torch.rand(1, 3, 640, 640), out, opset=17)
    assert meta["checker"] == "ok"
    n_j = len(onnx.load(str(out)).graph.node)

    out_b = tmp_path / "group_a_base.onnx"
    export_onnx(DecodeOnly(m_base), torch.rand(1, 3, 640, 640), out_b, opset=17)
    n_a = len(onnx.load(str(out_b)).graph.node)
    assert n_j < n_a, f"Expected fewer ONNX nodes for shared head ({n_j} vs {n_a})"


def test_dw_shared_rejects_task_interact_and_supports_pdc() -> None:
    with pytest.raises(ValueError, match="task_interact"):
        YOLO11(
            nc=1,
            variant="s",
            official=True,
            head_mode="p2",
            stage5_scale=0.5,
            stage5_c3k=False,
            cls_min_ch=128,
            box_mode="dw_shared",
            task_interact="v1",
        )

    m_pdc = YOLO11(
        nc=1,
        variant="s",
        official=True,
        head_mode="p2",
        stage5_scale=0.5,
        stage5_c3k=False,
        cls_min_ch=128,
        box_mode="dw_shared",
        cls_context="pdc",
    ).eval()
    assert any(isinstance(mod, RepPDCDW) for mod in m_pdc.detect.cv_share[0].modules())
    x = torch.randn(1, 3, 160, 160)
    with torch.no_grad():
        p0, _ = m_pdc(x)
        fuse_repconv(m_pdc)
        p1, _ = m_pdc(x)
    assert (p0 - p1).abs().max().item() < 1e-4


def test_group_j_rep_shared_dual_reppdc_fuse_and_onnx(tmp_path: Path) -> None:
    cfg_j = build_config("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_cv23_shared_seed42")
    cfg_jr = build_config("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_cv23_shared_rep_seed42")
    assert cfg_jr["model"]["params"]["box_mode"] == "dw_shared_rep"

    m_j = build_model(cfg_j, nc=1).eval()
    m_jr = build_model(cfg_jr, nc=1).eval()
    assert m_jr.detect.cv_share is not None
    rep_blocks = [mod for mod in m_jr.detect.cv_share[0].modules() if isinstance(mod, RepPDCDW)]
    assert len(rep_blocks) == 2

    # Train forward + backward
    m_jr.train()
    raw = m_jr(torch.rand(1, 3, 160, 160))
    (raw["scores"].sum() + raw["boxes"].sum()).backward()
    m_jr.eval()

    # Exact deploy fusion equivalence
    x = torch.randn(1, 3, 160, 160)
    with torch.no_grad():
        p0, _ = m_jr(x)
        fuse_repconv(m_jr)
        p1, _ = m_jr(x)
    assert (p0 - p1).abs().max().item() < 1e-4
    assert all(mod.deploy is True and mod.rbr_reparam.kernel_size == (3, 3) for mod in rep_blocks)
    fuse_repconv(m_j)

    onnx = pytest.importorskip("onnx")
    from export import DecodeOnly, export_onnx

    from collections import Counter

    out_j = tmp_path / "j.onnx"
    out_jr = tmp_path / "j_rep.onnx"
    assert export_onnx(DecodeOnly(m_j), torch.rand(1, 3, 640, 640), out_j, opset=17)["checker"] == "ok"
    assert export_onnx(DecodeOnly(m_jr), torch.rand(1, 3, 640, 640), out_jr, opset=17)["checker"] == "ok"
    ops_j = Counter(n.op_type for n in onnx.load(str(out_j)).graph.node if n.op_type != "Identity")
    ops_jr = Counter(n.op_type for n in onnx.load(str(out_jr)).graph.node if n.op_type != "Identity")
    assert ops_jr == ops_j, f"Op mismatch: {ops_jr} vs {ops_j}"

