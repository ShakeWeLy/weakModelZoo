"""Part II Step 2 (Detect/cv2 算力减负 + 分层保护式结构剪枝) 单元测试与端到端集成测试。

运行（仓库根目录）::

    pytest experiments/detection/project2_2612/tests/test_part2_step2_prune.py -v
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

from analyze_cost import _resolve_target_specs  # noqa: E402
from export import DecodeOnly, export_onnx, resolve_export_dir  # noqa: E402
from prune import prune_and_finetune, resolve_prune_runs_dir  # noqa: E402
from src.analysis import count_parameters  # noqa: E402
from src.analysis.complexity import _estimate_flops  # noqa: E402
from src.models.detection.YOLO.prune_yolo11 import (  # noqa: E402
    PRUNE_PRESETS,
    apply_prune_spec,
    compute_taylor1_scores,
    prune_yolo11_model,
)
from src.models.detection.YOLO.yolo11 import YOLO11  # noqa: E402
from trainer.config import build_config  # noqa: E402
from trainer.criterion import build_criterion  # noqa: E402
from trainer.data import YoloDetDataset, collate_fn  # noqa: E402
from trainer.models import build_model  # noqa: E402


def _ctx_ca_kwargs(**overrides) -> dict:
    base = dict(
        variant="s",
        nc=1,
        reg_max=16,
        official=True,
        head_mode="p2",
        stage5_scale=0.5,
        stage5_c3k=False,
        cls_context="ca",
    )
    base.update(overrides)
    return base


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


@pytest.mark.parametrize("box_mode", ["std", "half", "dw", "dw_half"])
def test_box_mode_variants_forward_backward_onnx_and_cost(tmp_path: Path, box_mode: str) -> None:
    model = YOLO11(**_ctx_ca_kwargs(box_mode=box_mode))
    x = torch.rand(1, 3, 640, 640)
    raw_train = model(x)
    assert isinstance(raw_train, dict) and "boxes" in raw_train and "scores" in raw_train
    (raw_train["boxes"].sum() + raw_train["scores"].sum()).backward()

    model.eval()
    with torch.no_grad():
        preds, feats = model(x)
    assert tuple(preds.shape) == (1, 25600, 6)
    assert isinstance(feats, dict) and len(feats["feats"]) == 1

    # analyze_cost dynamic detection branch labels should work on every box_mode
    specs = _resolve_target_specs(model, "full")
    assert any(path == "detect.cv2" for _, path, _, _ in specs)
    if box_mode in ("dw", "dw_half"):
        assert any(path == "detect.cv2.0.0" and "DW+PW" in label for label, path, _, _ in specs)

    onnx_path = tmp_path / f"box_{box_mode}.onnx"
    meta = export_onnx(DecodeOnly(model), x, onnx_path, opset=17)
    assert onnx_path.is_file()
    assert meta["checker"] == "ok"


def test_box_mode_flops_strictly_decrease() -> None:
    x = torch.zeros(1, 3, 640, 640)
    cv2_flops = {}
    for bm in ("std", "half", "dw", "dw_half"):
        m = YOLO11(**_ctx_ca_kwargs(box_mode=bm)).eval()
        captured: list[tuple[torch.nn.Module, tuple]] = []
        handles = [
            branch.register_forward_hook(lambda mod, inp, _out: captured.append((mod, inp)))
            for branch in m.detect.cv2
        ]
        try:
            with torch.inference_mode():
                m(x)
        finally:
            for h in handles:
                h.remove()
        cv2_flops[bm] = sum(_estimate_flops(mod, inp, torch.device("cpu")) for mod, inp in captured)
        assert cv2_flops[bm] > 0

    assert cv2_flops["half"] < cv2_flops["std"] * 0.5
    assert cv2_flops["dw"] < cv2_flops["std"] * 0.5
    assert cv2_flops["dw_half"] < cv2_flops["half"] * 0.6


@pytest.mark.parametrize("variant_suffix", ["boxhalf", "boxdw", "boxdwhalf"])
def test_box_mode_toml_configs_load_cleanly(variant_suffix: str) -> None:
    name = f"yolo11s_official_p2_lite5_clsgain_nwd_ctx_ca_{variant_suffix}_seed42"
    cfg = build_config(name)
    assert cfg["experiments"].get("runs_dir") == "prunes"
    m = build_model(cfg, nc=1).eval()
    x = torch.zeros(1, 3, 320, 320)
    out, _ = m(x)
    assert out.shape[0] == 1 and out.shape[2] == 6


def test_ultra_tiny_scratch_toml_matches_pruned_params_and_bias_init() -> None:
    cfg = build_config("yolo11s_official_p2_lite5_clsgain_nwd_cv3w128_ultra_tiny_scratch_seed42")
    assert cfg["experiments"].get("runs_dir") == "prunes"
    m = build_model(cfg, nc=1).eval()
    assert count_parameters(m)["total"] == 776_945
    assert torch.allclose(m.detect.cv2[0][2].bias, torch.ones_like(m.detect.cv2[0][2].bias))
    out, _ = m(torch.zeros(1, 3, 640, 640))
    assert tuple(out.shape) == (1, 25600, 6)


def test_prunes_dir_and_export_mirroring(tmp_path: Path) -> None:
    assert resolve_prune_runs_dir({"experiments": {"runs_dir": "runs"}}) == "prunes"
    rel_exp = resolve_prune_runs_dir(
        {"experiments": {"runs_dir": "runs"}},
        Path("experiments/detection/project2_2612/prunes"),
    )
    assert rel_exp == str((PROJECT_DIR / "prunes").resolve())
    abs_runs = str(tmp_path / "runs")
    assert resolve_prune_runs_dir({"experiments": {"runs_dir": abs_runs}}) == str(tmp_path / "prunes")
    pruned_run = tmp_path / "project2_2612" / "prunes" / "ModelA" / "2026-12-19_001_Prune_V1"
    assert resolve_export_dir(pruned_run) == (tmp_path / "project2_2612" / "exports" / "ModelA" / "2026-12-19_001_Prune_V1").resolve()


@pytest.mark.parametrize("preset_name", tuple(PRUNE_PRESETS.keys()))
def test_prune_presets_protect_p2_and_shrink_target_stages(preset_name: str) -> None:
    teacher = YOLO11(**_ctx_ca_kwargs()).eval()
    p_stem_before = count_parameters(teacher.backbone.stem)["total"]
    p_s2_before = count_parameters(teacher.backbone.stage2)["total"]
    p_p2_before = count_parameters(teacher.neck.c3k2_p2)["total"]
    p_cv3_before = count_parameters(teacher.detect.cv3)["total"]
    p_s5_before = count_parameters(teacher.backbone.stage5)["total"]
    p_total_before = count_parameters(teacher)["total"]

    student = YOLO11(**_ctx_ca_kwargs()).eval()
    preset_kwargs = {k: v for k, v in PRUNE_PRESETS[preset_name].items() if k != "desc"}
    spec = prune_yolo11_model(student, **preset_kwargs, criterion="bn_gamma")

    # 1. Shallow P2 path & detect.cv3 must remain 100% intact
    assert count_parameters(student.backbone.stem)["total"] == p_stem_before
    assert count_parameters(student.backbone.stage2)["total"] == p_s2_before
    assert count_parameters(student.neck.c3k2_p2)["total"] == p_p2_before
    assert count_parameters(student.detect.cv3)["total"] == p_cv3_before

    # 2. Total params must drop (and stage5 must drop for all P4/5 presets)
    p_total_after = count_parameters(student)["total"]
    assert p_total_after < p_total_before
    if PRUNE_PRESETS[preset_name]["stage5_prune"] > 0:
        assert count_parameters(student.backbone.stage5)["total"] < p_s5_before

    # 3. Forward/backward + rebuild parity via prune_spec
    x = torch.rand(1, 3, 640, 640)
    student.train()
    raw_train = student(x)
    assert isinstance(raw_train, dict) and "boxes" in raw_train and "scores" in raw_train
    (raw_train["boxes"].sum() + raw_train["scores"].sum()).backward()

    student.eval()
    rebuilt = YOLO11(**_ctx_ca_kwargs())
    apply_prune_spec(rebuilt, spec)
    rebuilt.load_state_dict(student.state_dict())
    rebuilt.eval()
    with torch.no_grad():
        r_preds, _ = rebuilt(x)
        s_preds, _ = student(x)
    assert tuple(s_preds.shape) == (1, 25600, 6)
    assert torch.allclose(s_preds, r_preds, atol=1e-6)


@pytest.mark.parametrize("criterion", ["taylor1", "bn_gamma", "l1"])
def test_prune_criteria_including_taylor1_and_cv3w128_and_c3k(tmp_path: Path, criterion: str) -> None:
    cfg = {
        "model": {
            "arch": "yolo11",
            "params": {
                "variant": "s",
                "reg_max": 16,
                "official": True,
                "head_mode": "p2",
                "stage5_scale": 0.5,
                "stage5_c3k": True,
                "cls_context": "ca",
                "cls_min_ch": 128,
            },
        },
        "loss": {"cls": 2.0, "cls_loss": "bce", "box": 7.5, "dfl": 1.5, "nwd_weight": 0.5, "nwd_c": 12.0},
    }
    model = build_model(cfg, nc=1)

    grad_scores = None
    if criterion == "taylor1":
        data_dir = tmp_path / "calib_data"
        _create_dummy_dataset(data_dir, img_size=320, num_images=2)
        ds = YoloDetDataset(data_dir / "images" / "train", data_dir / "labels" / "train", 320, train=False)
        ld = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_fn)
        crit = build_criterion(cfg, model, 320)
        grad_scores = compute_taylor1_scores(model, crit, ld, torch.device("cpu"), max_batches=1)
        assert len(grad_scores) > 0

    spec = prune_yolo11_model(
        model,
        stage5_prune=0.5,
        stage4_prune=0.4,
        stage3_prune=0.2,
        cv2_prune=0.5,
        criterion=criterion,
        grad_scores=grad_scores,
    )
    cfg_rebuilt = yaml.safe_load(yaml.safe_dump(cfg))
    cfg_rebuilt["model"]["prune_spec"] = spec
    rebuilt = build_model(cfg_rebuilt, nc=1)
    rebuilt.load_state_dict(model.state_dict())

    onnx_path = tmp_path / f"pruned_{criterion}.onnx"
    meta = export_onnx(DecodeOnly(rebuilt.eval()), torch.rand(1, 3, 320, 320), onnx_path, opset=17)
    assert meta["checker"] == "ok"


def test_end_to_end_prune_cli_and_finetune(tmp_path: Path) -> None:
    img_size = 320
    data_dir = tmp_path / "Det_Fly_mock"
    _create_dummy_dataset(data_dir, img_size=img_size, num_images=4)

    runs_root = tmp_path / "runs"
    src_run = runs_root / "YOLO11_official_p2_lite5_clsgain_nwd_ctx_ca" / "2026-12-19_001_src_V1"
    (src_run / "checkpoints").mkdir(parents=True, exist_ok=True)

    cfg = {
        "experiments": {
            "name": "2026-12-19_001_src_V1",
            "runs_dir": str(runs_root),
            "date": "2026-12-19",
        },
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
    (src_run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    teacher = build_model(cfg, nc=1)
    torch.save(
        {"model": teacher.state_dict(), "epoch": 1, "nc": 1, "names": ["drone"], "img_size": img_size},
        src_run / "checkpoints" / "best.pth",
    )

    out_run = prune_and_finetune(
        Namespace(
            source_run_dir=src_run,
            source_checkpoint="best",
            preset="compact_p45",
            s5_prune=None,
            s4_prune=None,
            s3_prune=None,
            cv2_prune=None,
            round_to=8,
            min_ch=16,
            criterion="taylor1",
            calib_batches=2,
            calib_batch_size=2,
            finetune_epochs=1,
            lr=0.002,
            warmup_epochs=0.0,
            fast=False,
            seed=42,
            tag=None,
            name=None,
            prunes_dir=None,
            data_dir=data_dir,
            device="cpu",
            skip_zero_shot_eval=False,
            no_test=False,
            no_analyze=False,
        )
    )

    assert out_run.parents[1] == tmp_path / "prunes"
    assert (out_run / "prune_report.json").is_file()
    assert (out_run / "prune.log").is_file()
    report = json.loads((out_run / "prune_report.json").read_text(encoding="utf-8"))
    assert report["param_keep_ratio"] < 0.75
    assert report["before"]["params"]["backbone.stage2"] == report["after"]["params"]["backbone.stage2"]
    assert report["before"]["params"]["neck.c3k2_p2"] == report["after"]["params"]["neck.c3k2_p2"]
    assert report["before"]["params"]["detect.cv3"] == report["after"]["params"]["detect.cv3"]
    assert (out_run / "checkpoints" / "best.pth").is_file()
    assert (out_run / "summary.json").is_file()
    assert (out_run / "module_cost" / f"best_img{img_size}_b1" / "summary.json").is_file()
    assert (out_run / "head_analysis" / "test_best" / "head_summary.json").is_file()
    assert (out_run / "fn_analysis" / "test_best" / "fn_summary.json").is_file()
