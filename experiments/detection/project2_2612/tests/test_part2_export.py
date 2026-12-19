"""Part II Step 1 导出与对齐分析套件单元测试与端到端冒烟测试。

运行（仓库根目录）::

    pytest experiments/detection/project2_2612/tests/test_part2_export.py -v
"""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml

PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT = PROJECT_DIR.parents[2]
for _p in (str(PROJECT_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_export import _det_parity_metrics, analyze_export, compute_eval_parity_metrics  # noqa: E402
from export import DecodeOnly, export_onnx, export_run, resolve_export_dir, tensor_parity  # noqa: E402
from src.models.detection.YOLO.yolo11 import YOLO11  # noqa: E402
from trainer.data import YoloDetDataset  # noqa: E402


def test_resolve_export_dir_mirrors_runs(tmp_path: Path) -> None:
    run_dir = tmp_path / "project2_2612" / "runs" / "ModelA" / "2026-12-19_001_Run_V1"
    exp_dir = resolve_export_dir(run_dir)
    assert exp_dir == (tmp_path / "project2_2612" / "exports" / "ModelA" / "2026-12-19_001_Run_V1").resolve()

    prune_dir = tmp_path / "project2_2612" / "prunes" / "ModelA" / "2026-12-19_001_Prune_V1"
    assert resolve_export_dir(prune_dir) == (tmp_path / "project2_2612" / "exports" / "ModelA" / "2026-12-19_001_Prune_V1").resolve()

    custom = tmp_path / "custom_out"
    assert resolve_export_dir(run_dir, custom) == custom.resolve()

    fallback = tmp_path / "other" / "MyRun"
    fb_exp = resolve_export_dir(fallback)
    assert fb_exp.name == "MyRun" and fb_exp.parent.name == "exports"


@pytest.mark.parametrize(
    "name,params,expected_n",
    [
        ("official", {"variant": "s", "official": True, "head_mode": "p345"}, 8400),
        (
            "ctx_ca",
            {"variant": "s", "official": True, "head_mode": "p2", "stage5_scale": 0.5, "stage5_c3k": False, "cls_context": "ca"},
            25600,
        ),
        (
            "cv3w128",
            {"variant": "s", "official": True, "head_mode": "p2", "stage5_scale": 0.5, "stage5_c3k": False, "cls_min_ch": 128},
            25600,
        ),
    ],
)
def test_onnx_export_variants(tmp_path: Path, name: str, params: dict, expected_n: int) -> None:
    model = YOLO11(nc=1, **params).eval()
    x = torch.rand(1, 3, 640, 640)
    with torch.no_grad():
        ref, _ = model(x)
    assert tuple(ref.shape) == (1, expected_n, 6)

    onnx_path = tmp_path / f"{name}.onnx"
    meta = export_onnx(DecodeOnly(model), x, onnx_path, opset=17)
    assert onnx_path.is_file()
    assert meta["checker"] == "ok"
    assert meta["num_nodes"] > 20
    assert "Conv" in meta["op_counts"]
    if name == "ctx_ca":
        assert meta["sensitive_ops"].get("ReduceMean", 0) >= 2
        assert meta["conv_breakdown"].get("dw_dilated", 0) >= 1


def test_tensor_and_detection_parity_metrics() -> None:
    ref = torch.zeros(1, 20, 6)
    ref[0, 0] = torch.tensor([100.0, 100.0, 12.0, 12.0, 1.0, 0.85])
    ref[0, 1] = torch.tensor([200.0, 220.0, 10.0, 10.0, 1.0, 0.55])
    got = ref.clone()
    got[0, 0, 5] = 0.83
    got[0, 0, 0] = 100.2

    tp = tensor_parity(ref, got)
    assert tp["max_abs_err"] == pytest.approx(0.2, abs=1e-5)
    assert tp["cos_sim"] > 0.9999
    assert tp["row_close_frac"] == pytest.approx(0.95, abs=1e-6)

    dp = _det_parity_metrics(ref, got, conf_thres=0.25, iou_thres=0.6)
    assert dp["det_count_ref"] == 2
    assert dp["det_count_got"] == 2
    assert dp["top_conf_abs_diff"] == pytest.approx(0.02, abs=1e-5)
    assert dp["matched_iou_mean"] > 0.95
    assert dp["matched_rate_05"] == pytest.approx(1.0)

    # 2D (N, 6) 形态输入（real_sample_parity 中逐样本切片的真实形状）
    dp_2d = _det_parity_metrics(ref[0], got[0], conf_thres=0.25, iou_thres=0.6)
    assert dp_2d == dp


def _create_dummy_dataset(data_dir: Path, img_size: int = 320, num_images: int = 4) -> None:
    img_dir = data_dir / "images" / "test"
    lbl_dir = data_dir / "labels" / "test"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "data.yaml").write_text(yaml.safe_dump({"nc": 1, "names": ["drone"]}), encoding="utf-8")

    for i in range(num_images):
        stem = f"02000{i}"
        img = np.full((img_size, img_size, 3), 120 + i * 10, dtype=np.uint8)
        cv2.rectangle(img, (150, 150), (162, 162), (20, 20, 20), -1)
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), img)
        # tiny object 12x12 centered at (0.4875, 0.4875)
        (lbl_dir / f"{stem}.txt").write_text("0 0.4875 0.4875 0.0375 0.0375\n", encoding="utf-8")


def test_compute_eval_parity_metrics_and_fn_causes(tmp_path: Path) -> None:
    img_size = 320
    data_dir = tmp_path / "data"
    _create_dummy_dataset(data_dir, img_size=img_size, num_images=2)
    ds = YoloDetDataset(data_dir / "images" / "test", data_dir / "labels" / "test", img_size, train=False)

    # Image 0: exact TP hit; Image 1: cls_low (same box IoU=1.0, conf=0.10 < 0.25)
    p0 = torch.zeros(16, 6)
    p0[0] = torch.tensor([0.4875 * img_size, 0.4875 * img_size, 12.0, 12.0, 1.0, 0.90])
    p1 = torch.zeros(16, 6)
    p1[0] = torch.tensor([0.4875 * img_size, 0.4875 * img_size, 12.0, 12.0, 1.0, 0.10])

    m = compute_eval_parity_metrics([p0, p1], ds, img_size=img_size, names=["drone"], conf_thres=0.25, eval_conf=0.001)
    assert m["total_gt"] == 2
    assert m["tiny_gt"] == 2
    assert m["tp_at_conf"] == 1
    assert m["fn_at_conf"] == 1
    assert m["tiny_recall"] == pytest.approx(0.5)
    assert m["fn_breakdown"]["cls_low"] == 1


def test_end_to_end_export_and_analyze_cli(tmp_path: Path) -> None:
    img_size = 320
    data_dir = tmp_path / "Det_Fly_mock"
    _create_dummy_dataset(data_dir, img_size=img_size, num_images=4)

    proj_dir = tmp_path / "proj"
    run_dir = proj_dir / "runs" / "YOLO11_official_p2_lite5_clsgain_nwd_ctx_ca" / "2026-12-19_001_mock_V1"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    cfg = {
        "model": {
            "arch": "yolo11",
            "display_name": "YOLO11_official_p2_lite5_clsgain_nwd_ctx_ca",
            "params": {
                "variant": "s",
                "reg_max": 16,
                "official": True,
                "head_mode": "p2",
                "stage5_scale": 0.5,
                "stage5_c3k": False,
                "cls_context": "ca",
            },
        },
        "dataset": {"data_dir": str(data_dir), "image_size": img_size, "batch_size": 2, "num_workers": 0},
        "loss": {"cls": 2.0, "cls_loss": "bce", "nwd_weight": 0.5, "nwd_c": 12.0},
        "test": {"splits": ["test"], "conf_thres": 0.001, "iou_thres": 0.6, "vis_conf_thres": 0.25},
        "train": {"seed": 42, "amp": False},
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps({"best_map50_95": 0.5972}), encoding="utf-8")

    model = YOLO11(nc=1, **cfg["model"]["params"])
    torch.save(
        {"model": model.state_dict(), "epoch": 1, "nc": 1, "names": ["drone"], "img_size": img_size},
        run_dir / "checkpoints" / "best.pth",
    )

    # 1. Run export_run (CPU / --skip-engine)
    exp_args = Namespace(
        run_dir=run_dir,
        checkpoint="best",
        opset=17,
        engines="",
        skip_engine=True,
        reuse_onnx=False,
        reuse_engine=False,
        seed=42,
        workspace_gb=1,
        no_fuse=False,
        output_dir=None,
        ort_python=Path("/nonexistent/ort_python"),
    )
    report_path = export_run(exp_args)
    expected_export_dir = proj_dir / "exports" / "YOLO11_official_p2_lite5_clsgain_nwd_ctx_ca" / "2026-12-19_001_mock_V1"
    assert report_path == expected_export_dir / "report.json"
    assert (expected_export_dir / "best.onnx").is_file()
    assert (expected_export_dir / "ref.npz").is_file()
    assert (expected_export_dir / "README.md").is_file()

    # 2. Run analyze_export on CPU with 4 images
    ana_args = Namespace(
        run_dir=run_dir,
        export_dir=None,
        checkpoint="best",
        split="test",
        data_dir=data_dir,
        max_images=4,
        parity_samples=2,
        vis_num=2,
        seed=42,
        conf=0.25,
        eval_conf=0.001,
        iou=0.6,
        runs=1,
        warmup=1,
        iterations=2,
        include_ort=False,
        device="cpu",
        ort_python=Path("/nonexistent/ort_python"),
    )
    analysis_dir = analyze_export(ana_args)
    assert analysis_dir == expected_export_dir / "analysis" / "test_best"
    for fname in (
        "onnx_graph_analysis.json",
        "onnx_op_counts.csv",
        "real_sample_parity.json",
        "latency_benchmark.json",
        "latency_comparison.csv",
        "eval_parity_summary.json",
        "eval_parity_table.csv",
        "export_backend_comparison.png",
        "summary.json",
        "summary.md",
    ):
        assert (analysis_dir / fname).is_file(), f"缺少分析产物: {fname}"
    assert len(list((analysis_dir / "visualizations").glob("*_compare.png"))) == 2
