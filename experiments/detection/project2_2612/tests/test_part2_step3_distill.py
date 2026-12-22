"""Part II Step 3 (nano_p45 极限剪枝 + 知识蒸馏训练与导出) 单元测试与端到端集成测试。

运行（仓库根目录）::

    pytest experiments/detection/project2_2612/tests/test_part2_step3_distill.py -v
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

from distill import distill_and_eval, resolve_distills_dir  # noqa: E402
from export import DecodeOnly, export_onnx, resolve_export_dir  # noqa: E402
from src.analysis import count_parameters  # noqa: E402
from src.models.detection.YOLO.distill import DetectionDistillLoss  # noqa: E402
from src.models.detection.YOLO.prune_yolo11 import PRUNE_PRESETS, prune_yolo11_model  # noqa: E402
from src.models.detection.YOLO.yolo11 import YOLO11  # noqa: E402
from trainer.models import build_model  # noqa: E402


def _create_dummy_dataset(data_dir: Path, img_size: int = 320, num_images: int = 4) -> None:
    for split in ("train", "val", "test"):
        img_dir = data_dir / "images" / split
        lbl_dir = data_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for i in range(num_images):
            stem = f"{split}_{i:04d}"
            img = np.full((img_size, img_size, 3), 115 + i * 10, dtype=np.uint8)
            cv2.rectangle(img, (150, 150), (162, 162), (20, 20, 20), -1)
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img)
            (lbl_dir / f"{stem}.txt").write_text("0 0.4875 0.4875 0.0375 0.0375\n", encoding="utf-8")
    (data_dir / "data.yaml").write_text(yaml.safe_dump({"nc": 1, "names": ["drone"]}), encoding="utf-8")


def _cv3w128_cfg(data_dir: Path, runs_root: Path, img_size: int = 320) -> dict:
    return {
        "experiments": {
            "name": "2026-12-21_001_src_V1",
            "runs_dir": str(runs_root),
            "date": "2026-12-21",
        },
        "model": {
            "arch": "yolo11",
            "display_name": "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128",
            "params": {
                "variant": "s",
                "reg_max": 16,
                "official": True,
                "head_mode": "p2",
                "stage5_scale": 0.5,
                "stage5_c3k": False,
                "cls_min_ch": 128,
            },
        },
        "dataset": {"data_dir": str(data_dir), "image_size": img_size, "batch_size": 2, "num_workers": 0},
        "loss": {"cls": 2.0, "cls_loss": "bce", "box": 7.5, "dfl": 1.5, "nwd_weight": 0.5, "nwd_c": 12.0},
        "hyperparameters": {
            "optimizer": "sgd",
            "learning_rate": 0.01,
            "momentum": 0.937,
            "weight_decay": 0.0005,
            "num_epochs": 1,
            "lr_scheduler": "linear",
            "lr_final_factor": 0.01,
            "warmup_epochs": 0.0,
            "warmup_bias_lr": 0.1,
            "warmup_momentum": 0.8,
        },
        "test": {"splits": ["val", "test"], "conf_thres": 0.001, "iou_thres": 0.6, "vis_conf_thres": 0.25},
        "train": {"seed": 42, "amp": False},
    }


def test_nano_p45_preset_and_onnx_export(tmp_path: Path) -> None:
    model = YOLO11(
        variant="s", nc=1, reg_max=16, official=True, head_mode="p2", stage5_scale=0.5, stage5_c3k=False, cls_min_ch=128
    ).eval()
    p_p2_before = count_parameters(model.neck.c3k2_p2)["total"]
    p_cv3_before = count_parameters(model.detect.cv3)["total"]

    kw = {k: v for k, v in PRUNE_PRESETS["nano_p45"].items() if k != "desc"}
    spec = prune_yolo11_model(model, **kw, criterion="bn_gamma")
    assert count_parameters(model)["total"] < 600_000
    assert count_parameters(model.neck.c3k2_p2)["total"] == p_p2_before
    assert count_parameters(model.detect.cv3)["total"] == p_cv3_before
    assert len(spec["groups"]["detect.cv2"]) == 1 and spec["groups"]["detect.cv2"][0]["m0"] == 16

    meta = export_onnx(DecodeOnly(model), torch.rand(1, 3, 640, 640), tmp_path / "nano_p45.onnx", opset=17)
    assert meta["checker"] == "ok"


@pytest.mark.parametrize("feat_mode,s_ch,t_ch", [("cwd", 64, 64), ("mse", 64, 64), ("cwd", 32, 64)])
def test_detection_distill_loss_gradients_and_tiny_fallback(feat_mode: str, s_ch: int, t_ch: int) -> None:
    kd = DetectionDistillLoss(
        student_channels=[s_ch],
        teacher_channels=[t_ch],
        strides=[4.0],
        nc=1,
        reg_max=16,
        feat_mode=feat_mode,
    )
    b, h, w = 2, 40, 40
    n = h * w
    s_preds = {
        "boxes": torch.randn(b, 64, n, requires_grad=True),
        "scores": torch.randn(b, 1, n, requires_grad=True),
        "feats": [torch.randn(b, s_ch, h, w, requires_grad=True)],
    }
    t_preds = {
        "boxes": torch.randn(b, 64, n),
        "scores": torch.randn(b, 1, n),
        "feats": [torch.randn(b, t_ch, h, w)],
    }
    # 包含常规小目标与极微小 <2px 目标各一，验证兜底最近锚点逻辑
    targets = torch.tensor([
        [0, 0, 0.50, 0.50, 0.04, 0.04],
        [1, 0, 0.25, 0.25, 0.005, 0.005],
    ])
    loss, items = kd(s_preds, t_preds, targets)
    assert torch.isfinite(loss) and loss.item() > 0.0
    assert items.shape == (3,)
    assert (items >= 0).all()
    assert items[0].item() < 3.0  # 验证修复后 kd_feat 量级平稳不爆炸
    loss.backward()
    assert s_preds["boxes"].grad is not None and s_preds["scores"].grad is not None and s_preds["feats"][0].grad is not None


def test_distill_dir_mirroring(tmp_path: Path) -> None:
    assert resolve_distills_dir({"experiments": {"runs_dir": "runs"}}) == "distills"
    assert resolve_distills_dir({"experiments": {"runs_dir": "prunes"}}) == "distills"
    rel = resolve_distills_dir({"experiments": {"runs_dir": "runs"}}, Path("experiments/detection/project2_2612/distills"))
    assert rel == str((PROJECT_DIR / "distills").resolve())
    d_run = tmp_path / "project2_2612" / "distills" / "ModelK" / "2026-12-21_001_KD_V1"
    assert resolve_export_dir(d_run) == (tmp_path / "project2_2612" / "exports" / "ModelK" / "2026-12-21_001_KD_V1").resolve()


def test_end_to_end_nano_prune_and_distill_cli(tmp_path: Path) -> None:
    img_size = 320
    data_dir = tmp_path / "Det_Fly_mock"
    _create_dummy_dataset(data_dir, img_size=img_size, num_images=4)

    runs_root = tmp_path / "runs"
    t_run = runs_root / "YOLO11_official_p2_lite5_clsgain_nwd_cv3w128" / "2026-12-21_001_teacher_V1"
    (t_run / "checkpoints").mkdir(parents=True, exist_ok=True)
    cfg = _cv3w128_cfg(data_dir, runs_root, img_size=img_size)
    (t_run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    teacher = build_model(cfg, nc=1)
    torch.save(
        {"model": teacher.state_dict(), "epoch": 1, "nc": 1, "names": ["drone"], "img_size": img_size},
        t_run / "checkpoints" / "best.pth",
    )

    out_kd = distill_and_eval(
        Namespace(
            teacher_run=t_run,
            teacher_checkpoint="best",
            student_run=None,
            student_checkpoint="pruned_init",
            student_base_run=t_run,
            student_base_checkpoint="best",
            preset="nano_p45",
            criterion="taylor1",
            calib_batches=1,
            calib_batch_size=2,
            round_to=8,
            min_ch=16,
            no_kd=False,
            feat_mode="cwd",
            feat_gain=0.25,
            dfl_gain=0.5,
            cls_gain=0.25,
            temp_feat=2.0,
            temp_dfl=2.0,
            temp_cls=2.0,
            fg_mask_weight=4.0,
            bg_mask_weight=0.5,
            fg_cls_weight=4.0,
            hard_bg_cls_weight=2.0,
            hard_bg_thres=0.05,
            epochs=1,
            lr=0.002,
            warmup_epochs=0.0,
            fast=False,
            seed=42,
            tag="kd",
            name=None,
            distills_dir=None,
            data_dir=data_dir,
            device="cpu",
            no_test=False,
            no_analyze=False,
        )
    )

    assert out_kd.parents[1] == tmp_path / "distills"
    assert (out_kd / "distill.log").is_file()
    assert (out_kd / "distill_report.json").is_file()
    rep = json.loads((out_kd / "distill_report.json").read_text(encoding="utf-8"))
    assert rep["mode"] == "knowledge_distillation"
    assert rep["student_params"] < 600_000
    assert (out_kd / "checkpoints" / "best.pth").is_file()
    assert (out_kd / "module_cost" / f"best_img{img_size}_b1" / "summary.json").is_file()
    assert (out_kd / "head_analysis" / "test_best" / "head_summary.json").is_file()
    assert (out_kd / "fn_analysis" / "test_best" / "fn_summary.json").is_file()
    train_log = (out_kd / "train.log").read_text(encoding="utf-8")
    assert "kd_feat" in train_log and "kd_dfl" in train_log and "kd_cls" in train_log
