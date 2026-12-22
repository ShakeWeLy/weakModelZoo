"""Part II Step 3 知识蒸馏训练与极限剪枝对照入口：``Masked P2 CWD + DFL KL + Hard-BG/FG Cls KD``。

支持两种典型工作流（结果统一写入独立根目录 ``distills/<Model>/<Run>/``，不污染 ``runs/`` 或 ``prunes/``）：

1. **直接蒸馏已剪枝学生**（例如用 ``cv3w128_prune_compact_p45`` 蒸馏 ``cv3w128_prune_ultra_tiny``）：:

    python experiments/detection/project2_2612/distill.py \
        --teacher-run <compact_p45_run_dir> \
        --student-run <ultra_tiny_run_dir> \
        --student-checkpoint pruned_init \
        --epochs 50 --lr 0.002

2. **现场按超微预设（如 ``nano_p45`` ~0.52M）校准剪枝并执行蒸馏**（配合 ``--no-kd`` 可做纯微调严格对照）：:

    python experiments/detection/project2_2612/distill.py \
        --teacher-run <teacher_run_dir> \
        --student-base-run <base_model_run_dir> \
        --preset nano_p45 --criterion taylor1 --epochs 50 --lr 0.002
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR.parents[2]
for _p in (str(PROJECT_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from prune import _stage_stats  # noqa: E402
from src.models.detection.YOLO.prune_yolo11 import (  # noqa: E402
    PRUNE_PRESETS,
    compute_taylor1_scores,
    prune_yolo11_model,
)
from trainer import RunRecorder, Trainer, build_model, resolve_device, unique_run_name  # noqa: E402
from trainer.config import GLOBAL_CONFIG_PATH, deep_merge, load_toml, model_output_dir  # noqa: E402
from trainer.criterion import build_criterion  # noqa: E402
from trainer.data import YoloDetDataset, collate_fn, load_dataset_meta  # noqa: E402


def _resolve_path(raw: str | Path) -> Path:
    p = Path(raw).expanduser()
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def resolve_distills_dir(student_cfg: dict[str, Any], distills_dir: Path | None = None) -> str:
    """将输出目录统一隔离至 ``distills/``（样式同 ``exports/`` 与 ``prunes/``）。"""
    if distills_dir is not None:
        p = distills_dir.expanduser()
        if not p.is_absolute():
            p = (ROOT / p) if (len(p.parts) > 0 and p.parts[0] == "experiments") else (PROJECT_DIR / p)
        return str(p.resolve())
    raw = str(student_cfg.get("experiments", {}).get("runs_dir", "runs"))
    parts = list(Path(raw).parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] in ("runs", "prunes"):
            parts[idx] = "distills"
            return str(Path(*parts))
    return "distills"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher-run", type=Path, required=True, help="Teacher 模型 run 目录")
    parser.add_argument("--teacher-checkpoint", choices=("best", "last"), default="best")

    # 学生来源：二选一（已有剪枝/模型 run，或基座模型现场剪枝）
    parser.add_argument("--student-run", type=Path, default=None, help="直接加载已剪枝/预训练学生 run")
    parser.add_argument(
        "--student-checkpoint",
        choices=("pruned_init", "best", "last"),
        default="pruned_init",
        help="从 --student-run 初始化的权重（默认 pruned_init，利于对比同起点蒸馏与纯微调）",
    )
    parser.add_argument("--student-base-run", type=Path, default=None, help="用于现场剪枝的基座 run（需配 --preset）")
    parser.add_argument("--student-base-checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--preset", choices=tuple(PRUNE_PRESETS.keys()), default=None, help="现场剪枝预设档位，如 nano_p45")
    parser.add_argument("--criterion", choices=("taylor1", "bn_gamma", "l1"), default="taylor1")
    parser.add_argument("--calib-batches", type=int, default=16)
    parser.add_argument("--calib-batch-size", type=int, default=8)
    parser.add_argument("--round-to", type=int, default=8)
    parser.add_argument("--min-ch", type=int, default=16)

    # 蒸馏超参数与消融开关
    parser.add_argument("--no-kd", action="store_true", help="关闭蒸馏，仅做完全相同起点的纯微调基线对照")
    parser.add_argument("--feat-mode", choices=("cwd", "mse"), default="cwd")
    parser.add_argument("--feat-gain", type=float, default=0.25)
    parser.add_argument("--dfl-gain", type=float, default=0.5)
    parser.add_argument("--cls-gain", type=float, default=0.25)
    parser.add_argument("--temp-feat", type=float, default=2.0)
    parser.add_argument("--temp-dfl", type=float, default=2.0)
    parser.add_argument("--temp-cls", type=float, default=2.0)
    parser.add_argument("--fg-mask-weight", type=float, default=4.0)
    parser.add_argument("--bg-mask-weight", type=float, default=0.5)
    parser.add_argument("--fg-cls-weight", type=float, default=4.0)
    parser.add_argument("--hard-bg-cls-weight", type=float, default=2.0)
    parser.add_argument("--hard-bg-thres", type=float, default=0.05)

    # 训练与输出
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--fast", action="store_true", help="使用 20%% 训练采样做快速蒸馏验证")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--tag", default=None, help="自定义学生展示名后缀")
    parser.add_argument("--name", default=None, help="显式指定 run 名称")
    parser.add_argument("--distills-dir", type=Path, default=None, help="产出根目录（默认写入 distills/）")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-test", action="store_true")
    parser.add_argument("--no-analyze", action="store_true")
    return parser.parse_args()


def distill_and_eval(args: argparse.Namespace) -> Path:
    teacher_dir = _resolve_path(args.teacher_run)
    teacher_rec = RunRecorder.open(teacher_dir)
    teacher_cfg = teacher_rec.load_config()
    teacher_ckpt_p = teacher_rec.checkpoints_dir / f"{args.teacher_checkpoint}.pth"
    if not teacher_ckpt_p.is_file():
        raise FileNotFoundError(f"未找到 Teacher 权重: {teacher_ckpt_p}")

    if args.student_run is None and args.student_base_run is None:
        raise ValueError("必须指定 --student-run 或 (--student-base-run + --preset)")

    if args.student_run is not None:
        s_dir = _resolve_path(args.student_run)
        s_rec = RunRecorder.open(s_dir)
        s_cfg = s_rec.load_config()
        s_ckpt_p = s_rec.checkpoints_dir / f"{args.student_checkpoint}.pth"
        if not s_ckpt_p.is_file():
            # 若 pruned_init 不存在则退回 best.pth
            fallback = s_rec.checkpoints_dir / "best.pth"
            if fallback.is_file() and args.student_checkpoint == "pruned_init":
                s_ckpt_p = fallback
            else:
                raise FileNotFoundError(f"未找到 Student 权重: {s_ckpt_p}")
        s_ckpt = torch.load(s_ckpt_p, map_location="cpu", weights_only=False)
        nc = int(s_ckpt["nc"])
        names = list(s_ckpt["names"])
        img_size = int(s_ckpt["img_size"])
        data_dir = args.data_dir.expanduser().resolve() if args.data_dir else _resolve_path(s_cfg["dataset"]["data_dir"])
        load_dataset_meta(data_dir)
        device = resolve_device(args.device or s_cfg.get("train", {}).get("device"))

        student_model = build_model(s_cfg, nc)
        student_model.load_state_dict(s_ckpt["model"])
        student_model.to(device)
        student_stats = _stage_stats(student_model, img_size)
        base_display = str(s_cfg["model"].get("display_name") or s_cfg["model"]["arch"])
        prune_spec = s_cfg.get("model", {}).get("prune_spec")
        origin_desc = f"student_run={s_dir.name}({args.student_checkpoint})"
    else:
        if args.preset is None:
            raise ValueError("使用 --student-base-run 时必须同时指定 --preset")
        base_dir = _resolve_path(args.student_base_run)
        base_rec = RunRecorder.open(base_dir)
        s_cfg = base_rec.load_config()
        b_ckpt_p = base_rec.checkpoints_dir / f"{args.student_base_checkpoint}.pth"
        if not b_ckpt_p.is_file():
            raise FileNotFoundError(f"未找到 Student 基座权重: {b_ckpt_p}")
        b_ckpt = torch.load(b_ckpt_p, map_location="cpu", weights_only=False)
        nc = int(b_ckpt["nc"])
        names = list(b_ckpt["names"])
        img_size = int(b_ckpt["img_size"])
        data_dir = args.data_dir.expanduser().resolve() if args.data_dir else _resolve_path(s_cfg["dataset"]["data_dir"])
        load_dataset_meta(data_dir)
        device = resolve_device(args.device or s_cfg.get("train", {}).get("device"))

        student_model = build_model(s_cfg, nc)
        student_model.load_state_dict(b_ckpt["model"])
        student_model.to(device)

        grad_scores = None
        if args.criterion == "taylor1":
            print(f"== [1/3] 现场计算 Taylor1 重要度 (preset={args.preset}, batches={args.calib_batches})", flush=True)
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)
            calib_ds = YoloDetDataset(data_dir / "images" / "train", data_dir / "labels" / "train", img_size, train=False)
            calib_loader = DataLoader(calib_ds, batch_size=args.calib_batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
            crit_fn = build_criterion(s_cfg, student_model, img_size).to(device)
            grad_scores = compute_taylor1_scores(student_model, crit_fn, calib_loader, device, max_batches=args.calib_batches)
            del crit_fn

        preset_kw = {k: v for k, v in PRUNE_PRESETS[args.preset].items() if k != "desc"}
        prune_spec = prune_yolo11_model(
            student_model,
            **preset_kw,
            criterion=args.criterion,
            grad_scores=grad_scores,
            round_to=args.round_to,
            min_ch=args.min_ch,
        )
        student_stats = _stage_stats(student_model, img_size)
        raw_disp = str(s_cfg["model"].get("display_name") or s_cfg["model"]["arch"])
        base_display = f"{raw_disp}_prune_{args.preset}"
        origin_desc = f"pruned({base_dir.name}, preset={args.preset}, {args.criterion})"

    # Teacher 统计
    t_ckpt = torch.load(teacher_ckpt_p, map_location="cpu", weights_only=False)
    t_model = build_model(teacher_cfg, nc)
    t_model.load_state_dict(t_ckpt["model"])
    t_model.to(device).eval()
    teacher_stats = _stage_stats(t_model, img_size)
    del t_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cfg_new = copy.deepcopy(s_cfg)
    if args.fast:
        fast_sec = load_toml(GLOBAL_CONFIG_PATH).get("fast", {}) if GLOBAL_CONFIG_PATH.is_file() else {}
        cfg_new = deep_merge(cfg_new, fast_sec) if fast_sec else cfg_new
        cfg_new.setdefault("_meta", {})["fast"] = True

    tag_suffix = args.tag or ("ft" if args.no_kd else "kd")
    new_display = base_display if f"_{tag_suffix}" in base_display else f"{base_display}_{tag_suffix}"
    seed = int(args.seed if args.seed is not None else s_cfg.get("train", {}).get("seed", 42))
    today = datetime.now().strftime("%Y-%m-%d")

    cfg_new["dataset"]["data_dir"] = str(data_dir)
    cfg_new["experiments"]["runs_dir"] = resolve_distills_dir(s_cfg, args.distills_dir)
    cfg_new["model"]["display_name"] = new_display
    if prune_spec is not None:
        cfg_new["model"]["prune_spec"] = prune_spec
    cfg_new["hyperparameters"]["num_epochs"] = max(1, int(args.epochs))
    cfg_new["hyperparameters"]["learning_rate"] = float(args.lr)
    cfg_new["hyperparameters"]["warmup_epochs"] = float(args.warmup_epochs)
    cfg_new.setdefault("train", {})["seed"] = seed
    cfg_new["experiments"]["date"] = today

    cfg_new["distill"] = {
        "enabled": not bool(args.no_kd),
        "teacher_run_dir": str(teacher_dir),
        "teacher_checkpoint": args.teacher_checkpoint,
        "feat_mode": args.feat_mode,
        "feat_gain": float(args.feat_gain),
        "dfl_gain": float(args.dfl_gain),
        "cls_gain": float(args.cls_gain),
        "temp_feat": float(args.temp_feat),
        "temp_dfl": float(args.temp_dfl),
        "temp_cls": float(args.temp_cls),
        "fg_mask_weight": float(args.fg_mask_weight),
        "bg_mask_weight": float(args.bg_mask_weight),
        "fg_cls_weight": float(args.fg_cls_weight),
        "hard_bg_cls_weight": float(args.hard_bg_cls_weight),
        "hard_bg_thres": float(args.hard_bg_thres),
    }

    base_name = args.name or f"{today}_001_{new_display}_seed{seed}{'_fast' if args.fast else ''}_V1"
    distills_root = model_output_dir(cfg_new)
    run_name = unique_run_name(distills_root, base_name)
    cfg_new["experiments"]["name"] = run_name
    cfg_new["experiments"]["description"] = (
        f"{today} | {new_display} ({'no_kd' if args.no_kd else 'KD<-' + teacher_dir.name}, ep={args.epochs}) | seed={seed}"
    )

    recorder = RunRecorder.create(distills_root, run_name, cfg_new, overwrite=False)
    init_path = recorder.checkpoints_dir / "student_init.pth"
    student_model.cpu()
    torch.save(
        {
            "model": student_model.state_dict(),
            "epoch": 0,
            "nc": nc,
            "names": names,
            "img_size": img_size,
            **({"prune_spec": prune_spec} if prune_spec is not None else {}),
        },
        init_path,
    )
    del student_model
    cfg_new["train"]["init_checkpoint"] = str(init_path)
    with recorder.config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(dict(cfg_new), f, allow_unicode=True, sort_keys=False)

    distill_report = {
        "mode": "pure_finetune" if args.no_kd else "knowledge_distillation",
        "origin": origin_desc,
        "teacher_run_dir": str(teacher_dir),
        "teacher_params": teacher_stats["params"]["full"],
        "teacher_gflops": teacher_stats["gflops"].get("full"),
        "student_params": student_stats["params"]["full"],
        "student_gflops": student_stats["gflops"].get("full"),
        "distill_cfg": cfg_new["distill"],
    }
    (recorder.run_dir / "distill_report.json").write_text(
        json.dumps(distill_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (recorder.run_dir / "distill.log").write_text(
        "\n".join(
            [
                f"[{datetime.now().strftime('%F %T')}] distill.py started ({distill_report['mode']})",
                f"teacher : {teacher_dir} ({teacher_stats['params']['full']:,} params, {teacher_stats['gflops'].get('full')}G)",
                f"student : {origin_desc} ({student_stats['params']['full']:,} params, {student_stats['gflops'].get('full')}G)",
                f"epochs={args.epochs}, lr={args.lr}, fast={args.fast}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"== [2/3] 启动 {'纯微调对照' if args.no_kd else '知识蒸馏恢复'}: "
        f"{new_display} ({student_stats['params']['full']/1e6:.3f}M) <- "
        f"{teacher_dir.name} ({teacher_stats['params']['full']/1e6:.3f}M)",
        flush=True,
    )
    try:
        Trainer(cfg_new, recorder, device).fit()
    finally:
        recorder.close_logger()

    if not args.no_test:
        from eval import evaluate_run

        evaluate_run(recorder.run_dir, device=device)

    if not args.no_analyze:
        from analyze_cost import analyze_run as analyze_cost_run
        from analyze_fn import analyze_run as analyze_fn_run
        from analyze_heads import analyze_run as analyze_heads_run

        test_cfg = cfg_new.get("test", {})
        analyze_cost_run(recorder.run_dir, device=device, checkpoint="best")
        for sp in ("val", "test"):
            if (data_dir / "images" / sp).is_dir():
                analyze_heads_run(
                    recorder.run_dir,
                    device=device,
                    checkpoint="best",
                    split=sp,
                    conf=float(test_cfg.get("vis_conf_thres", 0.25)),
                    eval_conf=float(test_cfg.get("conf_thres", 0.001)),
                    iou=float(test_cfg.get("iou_thres", 0.6)),
                )
        if (data_dir / "images" / "test").is_dir():
            analyze_fn_run(
                recorder.run_dir,
                device=device,
                checkpoint="best",
                split="test",
                conf=float(test_cfg.get("vis_conf_thres", 0.25)),
                low_conf=float(test_cfg.get("conf_thres", 0.001)),
                iou=float(test_cfg.get("iou_thres", 0.6)),
                heatmaps=False,
            )

    with (recorder.run_dir / "distill.log").open("a", encoding="utf-8") as f:
        f.write(f"[{datetime.now().strftime('%F %T')}] completed: {recorder.run_dir}\n")
    print(f"== [3/3] 完成: {recorder.run_dir}", flush=True)
    return recorder.run_dir


def main() -> None:
    distill_and_eval(parse_args())


if __name__ == "__main__":
    main()
