"""Unit and smoke tests for project2_2612 cross-paradigm comparison baselines."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT = PROJECT_DIR.parents[2]
for _p in (str(PROJECT_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines.run_external_baselines import (  # noqa: E402
    ULTRALYTICS_YOLO_SPECS,
    build_torchvision_detector,
    evaluate_det_predictions,
    main as ext_main,
    parse_args as ext_parse_args,
)
from trainer import build_config, build_model  # noqa: E402
from trainer.criterion import build_criterion  # noqa: E402


def test_ultralytics_yolo_cli_options() -> None:
    for key in ("yolo11s_true", "yolo11n_true", "yolov10n_true", "yolov8n_true", "yolo11n_p2"):
        assert key in ULTRALYTICS_YOLO_SPECS
    args = ext_parse_args(
        ["-m", "yolo11n_true", "--cls-gain", "0.025", "--tag", "cls0025", "--export-trt", "--epochs", "100"]
    )
    assert args.model == "yolo11n_true"
    assert args.cls_gain == pytest.approx(0.025)
    assert args.tag == "cls0025"
    assert args.export_trt is True
    assert args.amp is False


@pytest.mark.parametrize(
    "model_name",
    ["yolo11n_seed42", "yolov8s_seed42", "yolov8n_seed42", "yolov5s_seed42"],
)
def test_new_yolo_baseline_configs_build_and_loss(model_name: str) -> None:
    cfg = build_config(model_name)
    model = build_model(cfg, nc=1)
    criterion = build_criterion(cfg, model, img_size=640)

    x = torch.rand(2, 3, 640, 640)
    targets = torch.tensor([[0.0, 0.0, 0.5, 0.5, 0.03, 0.03], [1.0, 0.0, 0.2, 0.3, 0.05, 0.04]])
    model.train()
    out = model(x)
    if isinstance(out, dict):
        loss, _ = criterion(out, targets)
    else:
        loss, _ = criterion([o.float() for o in out], targets)
    assert torch.isfinite(loss) and loss.item() > 0

    model.eval()
    with torch.no_grad():
        pred, _ = model(x)
    assert pred.shape[0] == 2


def test_evaluate_det_predictions_exact_and_tiny_bucket() -> None:
    # Image 0 has a <16px GT box matched cleanly; Image 1 has a <16px GT box missed
    det0 = torch.tensor([[100.0, 100.0, 110.0, 110.0, 0.9, 0.0]], dtype=torch.float32)
    gt0 = torch.tensor([[100.0, 100.0, 110.0, 110.0]], dtype=torch.float32)
    cls0 = torch.tensor([0.0], dtype=torch.float32)

    det1 = torch.zeros((0, 6), dtype=torch.float32)
    gt1 = torch.tensor([[200.0, 200.0, 210.0, 210.0]], dtype=torch.float32)
    cls1 = torch.tensor([0.0], dtype=torch.float32)

    res = evaluate_det_predictions([(det0, gt0, cls0), (det1, gt1, cls1)], names=["drone"])
    assert res["tiny_gt"] == 2
    assert pytest.approx(res["tiny_recall"], abs=1e-6) == 0.5
    assert res["tp_at_conf"] == 1
    assert res["fp_at_conf"] == 0
    assert res["fn_at_conf"] == 1
    # Under ap_per_class 101-pt interpolation, 1 TP @ 0.9 + 1 FN gives recall=0.5 & precision=1.0 -> AP50 in (0.45, 0.80]
    assert 0.45 <= res["map50"] <= 0.80


def _make_tiny_yolo_dataset(root: Path, n_per_split: int = 2) -> None:
    for sp in ("train", "val", "test"):
        (root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (root / "labels" / sp).mkdir(parents=True, exist_ok=True)
        for i in range(n_per_split):
            arr = np.full((128, 128, 3), 80 + i * 20, dtype=np.uint8)
            arr[60:68, 60:68] = [230, 230, 230]
            Image.fromarray(arr).save(root / "images" / sp / f"img_{i:02d}.jpg")
            (root / "labels" / sp / f"img_{i:02d}.txt").write_text("0 0.5 0.5 0.06 0.06\n", encoding="utf-8")
    (root / "data.yaml").write_text("nc: 1\nnames: ['drone']\n", encoding="utf-8")


@pytest.mark.parametrize("tv_model", ["fasterrcnn_r50_fpn", "ssd300_vgg16", "ssdlite320_mobilenet_v3"])
def test_torchvision_models_end_to_end_smoke(tmp_path: Path, tv_model: str) -> None:
    # Verify construction + 1 train forward/backward step + eval output
    m = build_torchvision_detector(tv_model, nc=1, img_size=128, init_mode="scratch")
    m.train()
    imgs = [torch.rand(3, 128, 128), torch.rand(3, 128, 128)]
    targets = [
        {"boxes": torch.tensor([[20.0, 20.0, 40.0, 40.0]]), "labels": torch.tensor([1], dtype=torch.int64)},
        {"boxes": torch.tensor([[50.0, 50.0, 70.0, 70.0]]), "labels": torch.tensor([1], dtype=torch.int64)},
    ]
    losses = m(imgs, targets)
    total_loss = sum(losses.values())
    assert torch.isfinite(total_loss)
    total_loss.backward()

    if tv_model == "ssdlite320_mobilenet_v3":
        # Run full CLI 1-epoch smoke test on CPU with SSDLite (fastest among the 3)
        data_dir = tmp_path / "Det_Fly_smoke"
        out_root = tmp_path / "ext_out"
        _make_tiny_yolo_dataset(data_dir, n_per_split=2)
        rc = ext_main(
            [
                "-m",
                tv_model,
                "--data-dir",
                str(data_dir),
                "--out-root",
                str(out_root),
                "--init-mode",
                "scratch",
                "--img-size",
                "128",
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--latency-warmup",
                "1",
                "--latency-runs",
                "2",
            ]
        )
        assert rc == 0
        summaries = list(out_root.glob("*/*/summary.json"))
        assert len(summaries) == 1
        data = json.loads(summaries[0].read_text(encoding="utf-8"))
        assert data["status"] == "completed"
        assert "test" in data["eval"]
        assert "tiny_recall" in data["eval"]["test"]
