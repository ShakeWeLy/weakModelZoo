"""训练入口：全局配置 + 模型配置合并后交给通用 Trainer。

用法（在项目根目录执行）：
    python experiments/detection/project2_2611/train.py -m sgc_yolov5s
    python experiments/detection/project2_2611/train.py -m yolov5s --epochs 50 --set train.mosaic_prob=0.5
    python experiments/detection/project2_2611/train.py -m yolov5s --quick -n _smoke --analyze   # 冒烟测试
    python experiments/detection/project2_2611/train.py -m yolov8s --quick -n _smoke_v8 --analyze
    python experiments/detection/project2_2611/train.py -m yolov8s --set model.params.variant=n
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trainer import (  # noqa: E402
    RunRecorder,
    Trainer,
    available_models,
    build_config,
    model_output_dir,
    resolve_device,
    unique_run_name,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-m", "--model", required=True,
                        help=f"configs/models/<model>.toml 或 toml 路径；可选: {', '.join(available_models())}")
    parser.add_argument("-n", "--name", default=None,
                        help="run 名称（覆盖 experiments.name）；已存在时默认清空重建")
    parser.add_argument("--no-overwrite", action="store_true", help="与 -n 联用：run 已存在时报错")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖 hyperparameters.num_epochs")
    parser.add_argument("--fast", action="store_true", help="合并 [fast] 快速初筛配置（每轮随机抽样 20%% 训练 batch，全量 val）")
    parser.add_argument("--train-fraction", type=float, default=None, help="每轮从全量洗牌训练集抽取的 batch 比例 (0, 1]，如 0.2 或 0.1")
    parser.add_argument("--limit-batches", type=int, default=None, help="每轮最多训练 batch 数（>0 时覆盖 train-fraction）")
    parser.add_argument("--quick", action="store_true", help="合并配置中的 [quick] 段，用于快速试跑")
    parser.add_argument("--device", default=None, help="覆盖 train.device")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="任意覆盖，如 --set dataset.batch_size=8 --set model.params.variant=m")
    parser.add_argument("--no-test", action="store_true",
                        help="训练结束后跳过自动评估（默认按 test.auto_eval=true 自动评估）")
    parser.add_argument("--analyze", action="store_true", help="强制开启训练后特征冗余分析（覆盖 analysis.auto_features=false）")
    parser.add_argument("--no-features", action="store_true", help="训练结束后跳过特征冗余分析（默认按 analysis.auto_features=true）")
    parser.add_argument("--no-cost", action="store_true", help="训练结束后跳过模块耗时与复杂度分析（默认按 analysis.auto_cost=true）")
    parser.add_argument("--no-heads", action="store_true", help="训练结束后跳过检测头与小目标尺度归因分析（默认按 analysis.auto_heads=true）")
    parser.add_argument("--no-analyze", action="store_true", help="训练结束后同时跳过特征分析、模块耗时分析与检测头归因分析")
    return parser.parse_args()


def _with_tag_before_version(name: str, tag: str) -> str:
    if f"_{tag}" in name:
        return name
    m = re.match(r"^(.*)(_V\d+)$", name)
    return f"{m.group(1)}_{tag}{m.group(2)}" if m else f"{name}_{tag}"


def resolve_run_name(args: argparse.Namespace, cfg: dict, runs_root: Path) -> tuple[str, bool]:
    exp = cfg["experiments"]
    if args.name is not None:
        name = args.name.strip()
        if not name:
            raise ValueError("-n / --name 不能为空")
        if args.no_overwrite and (runs_root / name).exists():
            raise FileExistsError(f"run 已存在（--no-overwrite）: {runs_root / name}")
        return name, True
    base = exp.get("name") or f"{exp['date']}_{cfg['model']['display_name']}_V1"
    tr = cfg.get("train", {})
    is_fast_subset = (not args.quick) and (
        args.fast or int(tr.get("limit_batches", 0)) > 0 or float(tr.get("train_fraction", 1.0)) < 1.0
    )
    if is_fast_subset:
        base = _with_tag_before_version(base, "fast")
    name = unique_run_name(runs_root, base)
    if name != base:
        print(f"[experiments] {base} 已存在，自动使用 {name}")
    return name, False


def main() -> None:
    args = parse_args()
    cfg = build_config(
        args.model,
        fast=args.fast,
        quick=args.quick,
        epochs=args.epochs,
        overrides=args.overrides,
    )
    if args.device:
        cfg["train"]["device"] = args.device
    if args.train_fraction is not None:
        cfg["train"]["train_fraction"] = float(args.train_fraction)
    if args.limit_batches is not None:
        cfg["train"]["limit_batches"] = int(args.limit_batches)
    if not args.quick:
        lb = int(cfg["train"].get("limit_batches", 0))
        tf = float(cfg["train"].get("train_fraction", 1.0))
        if lb > 0 or tf < 1.0:
            tag = f"[fast limit_batches={lb}]" if lb > 0 else f"[fast train_fraction={tf:g}]"
            desc = str(cfg["experiments"].get("description") or "").strip()
            if tag not in desc:
                cfg["experiments"]["description"] = f"{desc} | {tag}".strip(" |")
    if args.no_test:
        cfg.setdefault("test", {})["auto_eval"] = False
    analysis_cfg = cfg.setdefault("analysis", {})
    if args.analyze:
        analysis_cfg["auto_features"] = True
    if args.no_features or args.no_analyze:
        analysis_cfg["auto_features"] = False
    if args.no_cost or args.no_analyze:
        analysis_cfg["auto_cost"] = False
    if args.no_heads or args.no_analyze:
        analysis_cfg["auto_heads"] = False

    runs_root = model_output_dir(cfg)
    name, overwrite = resolve_run_name(args, cfg, runs_root)
    cfg["experiments"]["name"] = name
    if overwrite and (runs_root / name).exists():
        print(f"[experiments] 覆盖已有 run: {runs_root / name}")

    device = resolve_device(cfg["train"].get("device"))
    recorder = RunRecorder.create(runs_root, name, cfg, overwrite=overwrite)
    try:
        result = Trainer(cfg, recorder, device).fit()
    finally:
        recorder.close_logger()

    # Trainer records KeyboardInterrupt as an interrupted run and returns normally.
    # Propagate a nonzero exit status so multi-seed shell queues stop on Ctrl+C.
    if result.get("status") == "interrupted":
        raise SystemExit(130)

    if cfg.get("test", {}).get("auto_eval", True):
        from eval import evaluate_run

        evaluate_run(recorder.run_dir, device=device)

    if analysis_cfg.get("auto_features", True):
        from analyze_features import analyze_run as analyze_features_run
        from trainer.config import ROOT as _REPO_ROOT

        data_cfg_path = Path(cfg["dataset"]["data_dir"])
        data_root = data_cfg_path if data_cfg_path.is_absolute() else (_REPO_ROOT / data_cfg_path).resolve()
        feature_splits = analysis_cfg.get("splits") or [analysis_cfg.get("split", "val")]
        for feature_split in feature_splits:
            if not (data_root / "images" / str(feature_split)).is_dir():
                print(f"[warn] 特征分析跳过不存在的 split={feature_split}: {data_root}")
                continue
            analyze_features_run(
                recorder.run_dir,
                device=analysis_cfg.get("device") or device,
                checkpoint=str(analysis_cfg.get("checkpoint", "best")),
                split=str(feature_split),
                max_images=int(analysis_cfg.get("max_images", 64)),
                seed=int(analysis_cfg.get("seed", 42)),
                visualize_images=int(analysis_cfg.get("visualize_images", 8)),
            )

    if analysis_cfg.get("auto_cost", True):
        from analyze_cost import analyze_run as analyze_cost_run

        analyze_cost_run(
            recorder.run_dir,
            device=analysis_cfg.get("device") or device,
            checkpoint=str(analysis_cfg.get("checkpoint", "best")),
            batch_size=int(analysis_cfg.get("batch_size", 1)),
            runs=int(analysis_cfg.get("runs", 3)),
            warmup=int(analysis_cfg.get("warmup", 3)),
            iterations=int(analysis_cfg.get("iterations", 10)),
        )

    if analysis_cfg.get("auto_heads", True):
        from analyze_heads import analyze_run as analyze_heads_run
        from trainer.config import ROOT as _REPO_ROOT

        data_cfg_path = Path(cfg["dataset"]["data_dir"])
        data_root = data_cfg_path if data_cfg_path.is_absolute() else (_REPO_ROOT / data_cfg_path).resolve()
        test_cfg = cfg.get("test", {})
        head_splits = analysis_cfg.get("head_splits") or analysis_cfg.get("splits") or [analysis_cfg.get("split", "test")]
        for head_split in head_splits:
            if not (data_root / "images" / str(head_split)).is_dir():
                print(f"[warn] 检测头归因跳过不存在的 split={head_split}: {data_root}")
                continue
            analyze_heads_run(
                recorder.run_dir,
                device=analysis_cfg.get("device") or device,
                checkpoint=str(analysis_cfg.get("checkpoint", "best")),
                split=str(head_split),
                conf=float(test_cfg.get("vis_conf_thres", 0.25)),
                eval_conf=float(test_cfg.get("conf_thres", 0.001)),
                iou=float(test_cfg.get("iou_thres", 0.6)),
                max_det=int(test_cfg.get("max_det", 300)),
                batch_size=int(analysis_cfg.get("head_batch_size", 8)),
                visualize_num=int(test_cfg.get("visualize_num", 20)),
                vis_seed=int(test_cfg.get("vis_seed", 42)),
            )

    if analysis_cfg.get("auto_fn", False):
        from analyze_fn import analyze_run as analyze_fn_run
        from trainer.config import ROOT as _REPO_ROOT

        data_cfg_path = Path(cfg["dataset"]["data_dir"])
        data_root = data_cfg_path if data_cfg_path.is_absolute() else (_REPO_ROOT / data_cfg_path).resolve()
        test_cfg = cfg.get("test", {})
        fn_splits = analysis_cfg.get("fn_splits") or [analysis_cfg.get("split", "test")]
        for fn_split in fn_splits:
            if not (data_root / "images" / str(fn_split)).is_dir():
                print(f"[warn] 漏检归因跳过不存在的 split={fn_split}: {data_root}")
                continue
            analyze_fn_run(
                recorder.run_dir,
                device=analysis_cfg.get("device") or device,
                checkpoint=str(analysis_cfg.get("checkpoint", "best")),
                split=str(fn_split),
                conf=float(test_cfg.get("vis_conf_thres", 0.25)),
                low_conf=float(test_cfg.get("conf_thres", 0.001)),
                iou=float(test_cfg.get("iou_thres", 0.6)),
                max_det=int(test_cfg.get("max_det", 300)),
                batch_size=int(analysis_cfg.get("head_batch_size", 8)),
            )


if __name__ == "__main__":
    main()
