"""Part II Step 2 结构剪枝与微调恢复入口：``Detect/cv2`` 算力减负 + ``Stage4/5 + c3k2_p4`` 分层保护式剪枝。

用法（仓库根目录执行）::

    # 1. 使用预置分层档位（box_half / lite_p45 / compact_p45 / ultra_tiny）+ Taylor1 校准 + 微调恢复
    python experiments/detection/project2_2612/prune.py \
        experiments/detection/project2_2612/runs/YOLO11_official_p2_lite5_clsgain_nwd_ctx_ca/2026-12-17_001_YOLO11s_official_p2_lite5_clsgain_nwd_ctx_ca_seed42_V1 \
        --preset lite_p45 --criterion taylor1 --finetune-epochs 50

    # 2. 自定义比例 + 快速 20% 试跑
    python experiments/detection/project2_2612/prune.py <run_dir> \
        --s5-prune 0.625 --s4-prune 0.50 --s3-prune 0.25 --cv2-prune 0.50 --fast --finetune-epochs 30

流程：
1. 从已训好 run 的 ``config.yaml`` 与 ``best.pth`` 重建 Teacher 模型；
2. 若选用 ``taylor1``，在真实训练集抽取 ``--calib-batches`` 个 batch，用原损失函数（含 ``cls=2.0 + NWD``）计算通道一阶泰勒重要性 ``|w * grad|``；
3. 调用 ``prune_yolo11_model`` 对 ``Stage5/Stage4/Neck.c3k2_p4/(可选 Stage3)/Detect.cv2`` 执行物理剪枝，完全保护 ``stem/stage2/c3k2_p2/detect.cv3``；
4. 统计剪枝前后参数量、FLOPs 与各阶段缩减明细，写入 ``prune_report.json`` 并测零样本（zero-shot）精度；
5. 若 ``--finetune-epochs > 0``，自动以 ``train.init_checkpoint`` 启动 ``Trainer`` 恢复训练，并串行执行 ``eval.py``、``analyze_cost.py``、``analyze_heads.py`` 与 ``analyze_fn.py``。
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

from src.analysis import count_parameters  # noqa: E402
from src.analysis.complexity import _estimate_flops  # noqa: E402
from src.models.detection.YOLO.prune_yolo11 import (  # noqa: E402
    PRUNE_PRESETS,
    compute_taylor1_scores,
    prune_yolo11_model,
)
from trainer import RunRecorder, Trainer, build_model, evaluate, resolve_device, unique_run_name  # noqa: E402
from trainer.config import GLOBAL_CONFIG_PATH, deep_merge, load_toml, model_output_dir  # noqa: E402
from trainer.criterion import build_criterion  # noqa: E402
from trainer.data import YoloDetDataset, collate_fn, load_dataset_meta  # noqa: E402


def _resolve_data_dir(cfg: dict[str, Any], override: Path | None) -> Path:
    raw = override if override is not None else Path(cfg["dataset"]["data_dir"])
    return raw.expanduser().resolve() if raw.is_absolute() else (ROOT / raw).resolve()


def resolve_prune_runs_dir(src_cfg: dict[str, Any], prunes_dir: Path | None = None) -> str:
    """将 ``runs`` 映射为独立根目录 ``prunes``（风格同 ``exports/``）。"""
    if prunes_dir is not None:
        p = prunes_dir.expanduser()
        if not p.is_absolute():
            p = (ROOT / p) if (len(p.parts) > 0 and p.parts[0] == "experiments") else (PROJECT_DIR / p)
        return str(p.resolve())
    raw = str(src_cfg.get("experiments", {}).get("runs_dir", "runs"))
    parts = list(Path(raw).parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "runs":
            parts[idx] = "prunes"
            return str(Path(*parts))
    return "prunes"


def _stage_stats(model: torch.nn.Module, img_size: int) -> dict[str, Any]:
    device = next(model.parameters()).device
    x = torch.zeros(1, 3, img_size, img_size, device=device)
    specs = {
        "full": model,
        "backbone.stage2": model.backbone.stage2,
        "backbone.stage3": model.backbone.stage3,
        "backbone.stage4": model.backbone.stage4,
        "backbone.stage5": model.backbone.stage5,
        "neck.c3k2_p4": model.neck.c3k2_p4,
        "neck.c3k2_p3": model.neck.c3k2_p3,
        "neck.c3k2_p2": model.neck.c3k2_p2,
        "detect.cv2": model.detect.cv2,
        "detect.cv3": model.detect.cv3,
    }
    was_training = model.training
    model.eval()
    params = {k: int(count_parameters(m)["total"]) for k, m in specs.items()}
    flops_map: dict[str, float] = {}
    captured: dict[str, list[tuple[torch.nn.Module, tuple[Any, ...]]]] = {k: [] for k in specs if k != "full"}
    handles = []
    for k, mod in specs.items():
        if k == "full":
            continue
        targets = list(mod) if isinstance(mod, torch.nn.ModuleList) else [mod]
        for sub in targets:

            def _hook(m: torch.nn.Module, inp: tuple[Any, ...], _out: Any, key: str = k) -> None:
                captured[key].append((m, inp))

            handles.append(sub.register_forward_hook(_hook))
    try:
        with torch.inference_mode():
            model(x)
    finally:
        for h in handles:
            h.remove()

    try:
        flops_map["full"] = round(float(_estimate_flops(model, (x,), device)) / 1e9, 4)
        for k in specs:
            if k == "full":
                continue
            calls = captured.get(k, [])
            total_f = sum(_estimate_flops(sub_m, inp, device) for sub_m, inp in calls)
            flops_map[k] = round(float(total_f) / 1e9, 4)
    except Exception:
        pass
    model.train(was_training)
    return {"params": params, "gflops": flops_map}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source_run_dir", type=Path, help="预训练 Teacher run 目录（含 config.yaml 与 checkpoints/）")
    parser.add_argument("--source-checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--preset", choices=tuple(PRUNE_PRESETS.keys()), default="lite_p45", help="分层剪枝预设档位")
    parser.add_argument("--s5-prune", type=float, default=None, help="覆盖 Stage5 剪枝率")
    parser.add_argument("--s4-prune", type=float, default=None, help="覆盖 Stage4+c3k2_p4 剪枝率")
    parser.add_argument("--s3-prune", type=float, default=None, help="覆盖 Stage3+c3k2_p3 剪枝率")
    parser.add_argument("--cv2-prune", type=float, default=None, help="覆盖 Detect/cv2 剪枝率")
    parser.add_argument("--round-to", type=int, default=8, help="保留通道对齐倍数（默认 8，利于 TensorCore）")
    parser.add_argument("--min-ch", type=int, default=16, help="最小保留通道数")
    parser.add_argument("--criterion", choices=("taylor1", "bn_gamma", "l1"), default="taylor1")
    parser.add_argument("--calib-batches", type=int, default=8, help="Taylor1 校准所用真实训练 batch 数")
    parser.add_argument("--calib-batch-size", type=int, default=8, help="Taylor1 校准 batch size")
    parser.add_argument("--finetune-epochs", type=int, default=50, help="剪枝后微调 epoch 数（0 表示只保留零样本剪枝权重）")
    parser.add_argument("--lr", type=float, default=0.002, help="微调初始学习率（默认 0.002，较从头训更稳）")
    parser.add_argument("--warmup-epochs", type=float, default=1.0, help="微调 warmup epoch 数")
    parser.add_argument("--fast", action="store_true", help="微调使用 20%% 训练采样（快速消融验证）")
    parser.add_argument("--seed", type=int, default=None, help="微调随机种子（默认沿用源配置）")
    parser.add_argument("--tag", default=None, help="输出模型/目录自定义标签（默认沿用 preset）")
    parser.add_argument("--name", default=None, help="显式指定 run 名称")
    parser.add_argument("--prunes-dir", type=Path, default=None, help="剪枝产出根目录（默认写入 prunes/，镜像 runs/）")
    parser.add_argument("--data-dir", type=Path, default=None, help="覆盖 dataset.data_dir")
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-zero-shot-eval", action="store_true", help="跳过剪枝后未微调的零样本评估")
    parser.add_argument("--no-test", action="store_true", help="跳过最终 val/test 自动评估")
    parser.add_argument("--no-analyze", action="store_true", help="跳过训练后 analyze_cost / heads / features / fn")
    return parser.parse_args()


def prune_and_finetune(args: argparse.Namespace) -> Path:
    src_run = args.source_run_dir.expanduser().resolve()
    src_rec = RunRecorder.open(src_run)
    src_cfg = src_rec.load_config()
    ckpt_path = src_rec.checkpoints_dir / f"{args.source_checkpoint}.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"未找到源权重: {ckpt_path}")

    device = resolve_device(args.device or src_cfg.get("train", {}).get("device"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    nc = int(ckpt["nc"])
    names = list(ckpt["names"])
    img_size = int(ckpt["img_size"])
    data_dir = _resolve_data_dir(src_cfg, args.data_dir)
    load_dataset_meta(data_dir)

    preset_cfg = PRUNE_PRESETS[args.preset]
    s5_r = float(preset_cfg["stage5_prune"] if args.s5_prune is None else args.s5_prune)
    s4_r = float(preset_cfg["stage4_prune"] if args.s4_prune is None else args.s4_prune)
    s3_r = float(preset_cfg["stage3_prune"] if args.s3_prune is None else args.s3_prune)
    cv2_r = float(preset_cfg["cv2_prune"] if args.cv2_prune is None else args.cv2_prune)
    tag = args.tag or args.preset

    # 重建源模型并加载权重
    model = build_model(src_cfg, nc)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    before_stats = _stage_stats(model, img_size)
    prune_log_lines: list[str] = [
        f"[{datetime.now().strftime('%F %T')}] prune.py started",
        f"source_run   : {src_run} (ckpt={args.source_checkpoint})",
        f"preset       : {args.preset} | s5={s5_r:.3f}, s4={s4_r:.3f}, s3={s3_r:.3f}, cv2={cv2_r:.3f}",
        f"criterion    : {args.criterion} (calib_batches={args.calib_batches if args.criterion == 'taylor1' else 0})",
        f"before       : params={before_stats['params']['full']:,} FLOPs={before_stats['gflops'].get('full', 0):.3f}G",
    ]
    print(
        f"== 加载源模型: {src_run.name} ({args.source_checkpoint}) | "
        f"params={before_stats['params']['full']:,} FLOPs={before_stats['gflops'].get('full', 0):.3f}G",
        flush=True,
    )

    # 1) 重要性校准（可选 Taylor1）
    grad_scores = None
    if args.criterion == "taylor1":
        print(f"== [1/4] 计算 Taylor1 通道重要性 (batches={args.calib_batches}, device={device})", flush=True)
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        calib_ds = YoloDetDataset(data_dir / "images" / "train", data_dir / "labels" / "train", img_size, train=False)
        calib_loader = DataLoader(
            calib_ds,
            batch_size=args.calib_batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=collate_fn,
        )
        criterion_fn = build_criterion(src_cfg, model, img_size).to(device)
        grad_scores = compute_taylor1_scores(model, criterion_fn, calib_loader, device, max_batches=args.calib_batches)
        del criterion_fn
    else:
        print(f"== [1/4] 使用静态准则 {args.criterion} 剪枝", flush=True)

    # 2) 执行结构化通道剪枝
    print(
        f"== [2/4] 执行分层结构剪枝: preset={args.preset} "
        f"(s5={s5_r:.3f}, s4={s4_r:.3f}, s3={s3_r:.3f}, cv2={cv2_r:.3f})",
        flush=True,
    )
    prune_spec = prune_yolo11_model(
        model,
        stage5_prune=s5_r,
        stage4_prune=s4_r,
        stage3_prune=s3_r,
        cv2_prune=cv2_r,
        criterion=args.criterion,
        grad_scores=grad_scores,
        round_to=args.round_to,
        min_ch=args.min_ch,
    )
    after_stats = _stage_stats(model, img_size)
    p_before = before_stats["params"]["full"]
    p_after = after_stats["params"]["full"]
    f_before = before_stats["gflops"].get("full", 0.0)
    f_after = after_stats["gflops"].get("full", 0.0)
    prune_summary_line = (
        f"after        : params={p_after:,} ({p_after / p_before * 100:.1f}%, -{(1 - p_after / p_before) * 100:.1f}%) | "
        f"FLOPs={f_after:.3f}G ({(f_after / f_before * 100) if f_before else 0:.1f}%)"
    )
    prune_log_lines.append(prune_summary_line)
    for k in ("backbone.stage2", "backbone.stage3", "backbone.stage4", "backbone.stage5", "neck.c3k2_p4", "neck.c3k2_p2", "detect.cv2", "detect.cv3"):
        pb = before_stats["params"].get(k, 0)
        pa = after_stats["params"].get(k, 0)
        prune_log_lines.append(f"  stage {k:15s}: params {pb:>9,} -> {pa:>9,} ({(pa / pb * 100) if pb else 0:5.1f}%)")
    print(
        f"   剪枝后: params={p_after:,} ({p_after / p_before * 100:.1f}%, -{(1 - p_after / p_before) * 100:.1f}%) | "
        f"FLOPs={f_after:.3f}G ({(f_after / f_before * 100) if f_before else 0:.1f}%)",
        flush=True,
    )

    # 3) 构建目标 run 目录与 config.yaml
    cfg_new = copy.deepcopy(src_cfg)
    if args.fast:
        fast_section = load_toml(GLOBAL_CONFIG_PATH).get("fast", {}) if GLOBAL_CONFIG_PATH.is_file() else {}
        if fast_section:
            cfg_new = deep_merge(cfg_new, fast_section)
        else:
            cfg_new.setdefault("train", {})["train_fraction"] = 0.2
        cfg_new.setdefault("_meta", {})["fast"] = True
    src_display = str(src_cfg["model"].get("display_name") or src_cfg["model"]["arch"])
    new_display = f"{src_display}_prune_{tag}"
    seed = int(args.seed if args.seed is not None else src_cfg.get("train", {}).get("seed", 42))
    today = datetime.now().strftime("%Y-%m-%d")

    cfg_new["dataset"]["data_dir"] = str(data_dir)
    cfg_new["experiments"]["runs_dir"] = resolve_prune_runs_dir(src_cfg, getattr(args, "prunes_dir", None))
    cfg_new["model"]["display_name"] = new_display
    cfg_new["model"]["prune_spec"] = prune_spec
    cfg_new["hyperparameters"]["num_epochs"] = max(1, int(args.finetune_epochs))
    cfg_new["hyperparameters"]["learning_rate"] = float(args.lr)
    cfg_new["hyperparameters"]["warmup_epochs"] = float(args.warmup_epochs)
    cfg_new.setdefault("train", {})["seed"] = seed
    cfg_new["experiments"]["date"] = today
    base_name = args.name or f"{today}_001_{new_display}_seed{seed}{'_fast' if args.fast else ''}_V1"
    runs_root = model_output_dir(cfg_new)
    run_name = unique_run_name(runs_root, base_name)
    cfg_new["experiments"]["name"] = run_name
    cfg_new["experiments"]["description"] = (
        f"{today} | {new_display} ({args.criterion}, ep={args.finetune_epochs}) | seed={seed}"
    )

    # 保存临时剪枝初态权重供 Trainer 加载，先创建 RunRecorder
    recorder = RunRecorder.create(runs_root, run_name, cfg_new, overwrite=False)
    pruned_init_path = recorder.checkpoints_dir / "pruned_init.pth"
    model.cpu()
    torch.save(
        {
            "model": model.state_dict(),
            "epoch": 0,
            "nc": nc,
            "names": names,
            "img_size": img_size,
            "prune_spec": prune_spec,
        },
        pruned_init_path,
    )
    cfg_new["train"]["init_checkpoint"] = str(pruned_init_path)
    with recorder.config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(dict(cfg_new), f, allow_unicode=True, sort_keys=False)

    # 验证 rebuild 一致性：用 build_model(cfg_new, nc) 检验形状严格对齐
    verify_model = build_model(cfg_new, nc)
    verify_model.load_state_dict(torch.load(pruned_init_path, map_location="cpu", weights_only=False)["model"])
    del verify_model

    zero_shot: dict[str, Any] = {}
    if not args.skip_zero_shot_eval:
        print("== [3/4] 评估剪枝后零样本 (Zero-Shot) 精度", flush=True)
        model.to(device).eval()
        test_cfg = cfg_new.get("test", {})
        for sp in ("val", "test"):
            sp_img = data_dir / "images" / sp
            if not sp_img.is_dir():
                continue
            ds_sp = YoloDetDataset(sp_img, data_dir / "labels" / sp, img_size, train=False)
            ld_sp = DataLoader(ds_sp, batch_size=int(cfg_new["dataset"].get("batch_size", 16)), shuffle=False, num_workers=0, collate_fn=collate_fn)
            m = evaluate(
                model,
                ld_sp,
                device,
                img_size=img_size,
                names=names,
                conf_thres=float(test_cfg.get("conf_thres", 0.001)),
                iou_thres=float(test_cfg.get("iou_thres", 0.6)),
                max_det=int(test_cfg.get("max_det", 300)),
            )
            zero_shot[sp] = {
                "map50": float(m["map50"]),
                "map": float(m["map"]),
                "precision": float(m["precision"]),
                "recall": float(m["recall"]),
            }
            zero_shot_line = (
                f"zero-shot [{sp}] mAP50={m['map50']*100:.2f}% mAP50-95={m['map']*100:.2f}% "
                f"P={m['precision']*100:.2f}% R={m['recall']*100:.2f}%"
            )
            prune_log_lines.append(zero_shot_line)
            print(f"   {zero_shot_line}", flush=True)

    prune_report = {
        "source_run_dir": str(src_run),
        "source_checkpoint": str(ckpt_path),
        "preset": args.preset,
        "criterion": args.criterion,
        "calib_batches": args.calib_batches if args.criterion == "taylor1" else 0,
        "before": before_stats,
        "after": after_stats,
        "param_keep_ratio": round(p_after / max(p_before, 1), 4),
        "flops_keep_ratio": round(f_after / max(f_before, 1e-6), 4) if f_before else None,
        "zero_shot_eval": zero_shot,
        "prune_spec": prune_spec,
    }
    (recorder.run_dir / "prune_report.json").write_text(
        json.dumps(prune_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    prune_log_lines.append(f"finetune     : epochs={args.finetune_epochs}, lr={args.lr}, fast={args.fast}")
    (recorder.run_dir / "prune.log").write_text("\n".join(prune_log_lines) + "\n", encoding="utf-8")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4) 微调恢复训练 + 自动评估与分析
    if args.finetune_epochs > 0:
        print(f"== [4/4] 启动剪枝微调恢复 (epochs={args.finetune_epochs}, lr={args.lr}, fast={args.fast})", flush=True)
        try:
            Trainer(cfg_new, recorder, device).fit()
        finally:
            recorder.close_logger()
    else:
        print("== [4/4] finetune-epochs=0，直接以 pruned_init.pth 作为 best/last", flush=True)
        raw_state = torch.load(pruned_init_path, map_location="cpu", weights_only=False)
        torch.save(raw_state, recorder.checkpoints_dir / "best.pth")
        torch.save(raw_state, recorder.checkpoints_dir / "last.pth")
        recorder.update_summary(status="completed", completed_epochs=0)
        recorder.close_logger()

    if zero_shot:
        recorder.update_summary(zero_shot_eval=zero_shot, prune_summary={
            "preset": args.preset,
            "criterion": args.criterion,
            "params_before": p_before,
            "params_after": p_after,
            "gflops_before": f_before,
            "gflops_after": f_after,
        })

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

    with (recorder.run_dir / "prune.log").open("a", encoding="utf-8") as f:
        f.write(f"[{datetime.now().strftime('%F %T')}] completed: {recorder.run_dir}\n")
    print(f"== 剪枝与恢复完成: {recorder.run_dir}", flush=True)
    return recorder.run_dir


def main() -> None:
    prune_and_finetune(parse_args())


if __name__ == "__main__":
    main()
