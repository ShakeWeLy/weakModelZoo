"""Unit tests for Group I (boxdw_rep) multi-seed configs and I+B/C/D/E orthogonal combinations."""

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


@pytest.mark.parametrize(
    "cfg_name,expected_seed,expected_display",
    [
        (
            "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_seed43",
            43,
            "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep",
        ),
        (
            "yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_seed44",
            44,
            "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep",
        ),
    ],
)
def test_boxdw_rep_extra_seed_configs(cfg_name: str, expected_seed: int, expected_display: str) -> None:
    cfg = build_config(cfg_name)
    assert cfg["train"]["seed"] == expected_seed
    assert cfg["model"]["display_name"] == expected_display
    assert cfg["model"]["params"]["box_mode"] == "dw_rep"
    assert cfg["loss"]["cls"] == 2.0
    assert cfg["loss"]["nwd_weight"] == 0.5
    assert cfg["loss"]["nwd_c"] == 12.0


@pytest.mark.parametrize(
    "cfg_name,has_cv3_pdc,has_cv3_lcm,has_set_hbs",
    [
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc_seed42", True, False, False),
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_lcm_seed42", False, True, False),
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc_lcm_seed42", True, True, False),
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_set_hbs_seed42", False, False, True),
        ("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_boxdw_rep_pdc_set_hbs_seed42", True, False, True),
    ],
)
def test_boxdw_rep_combo_build_backward_fuse_and_onnx(
    tmp_path: Path,
    cfg_name: str,
    has_cv3_pdc: bool,
    has_cv3_lcm: bool,
    has_set_hbs: bool,
) -> None:
    cfg = build_config(cfg_name)
    assert cfg["model"]["params"]["box_mode"] == "dw_rep"
    if has_set_hbs:
        assert cfg["train"]["set_hbs_prob"] == 0.5
        assert cfg["train"]["set_hbs_rhos"] == [0.18, 0.28, 0.40]
        assert cfg["train"]["set_hbs_beta_min"] == 0.25
        assert cfg["train"]["set_hbs_beta_max"] == 0.70
        assert cfg["train"]["set_hbs_close_epochs"] == 10
    else:
        assert float(cfg["train"].get("set_hbs_prob", 0.0)) == 0.0

    m = build_model(cfg, nc=1).eval()

    # Check cv2 has two RepPDCDW blocks before fusion
    cv2_rep = [mod for mod in m.detect.cv2[0].modules() if isinstance(mod, RepPDCDW)]
    assert len(cv2_rep) == 2

    # Check cv3 modules match expected orthogonal combination
    cv3_rep = [mod for mod in m.detect.cv3[0].modules() if isinstance(mod, RepPDCDW)]
    cv3_lcm = [mod for mod in m.detect.cv3[0].modules() if isinstance(mod, DiffLCM)]
    assert (len(cv3_rep) == 1) is has_cv3_pdc
    assert (len(cv3_lcm) == 1) is has_cv3_lcm

    # Train forward + backward
    m.train()
    raw = m(torch.rand(1, 3, 160, 160))
    (raw["scores"].sum() + raw["boxes"].sum()).backward()
    m.eval()

    # Fusion equivalence check (folds cv2 RepPDCDW and optional cv3 RepPDCDW)
    x = torch.randn(1, 3, 160, 160)
    with torch.no_grad():
        p0, _ = m(x)
        fuse_repconv(m)
        p1, _ = m(x)
    assert (p0 - p1).abs().max().item() < 1e-4

    all_rep = [mod for mod in m.detect.modules() if isinstance(mod, RepPDCDW)]
    expected_rep_count = 3 if has_cv3_pdc else 2
    assert len(all_rep) == expected_rep_count
    assert all(mod.deploy is True and mod.rbr_reparam.kernel_size == (3, 3) for mod in all_rep)

    onnx = pytest.importorskip("onnx")
    from export import DecodeOnly, export_onnx

    out = tmp_path / f"{cfg_name}.onnx"
    meta = export_onnx(DecodeOnly(m), torch.rand(1, 3, 640, 640), out, opset=17)
    assert meta["checker"] == "ok"
    assert len(onnx.load(str(out)).graph.node) > 0
