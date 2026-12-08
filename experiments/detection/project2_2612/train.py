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
    parser.add_argument("--quick", action="store_true", help="合并配置中的 [quick] 段，用于快速试跑")
    parser.add_argument("--device", default=None, help="覆盖 train.device")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="任意覆盖，如 --set dataset.batch_size=8 --set model.params.variant=m")
    parser.add_argument("--no-test", action="store_true",
                        help="训练结束后跳过自动评估（默认按 test.auto_eval=true 自动评估）")
    parser.add_argument("--analyze", action="store_true", help="强制开启训练后特征冗余分析（覆盖 analysis.auto_features=false）")
    parser.add_argument("--no-features", action="store_true", help="训练结束后跳过特征冗余分析（默认按 analysis.auto_features=true）")
    parser.add_argument("--no-cost", action="store_true", help="训练结束后跳过模块耗时与复杂度分析（默认按 analysis.auto_cost=true）")
    parser.add_argument("--no-analyze", action="store_true", help="训练结束后同时跳过特征分析与模块耗时分析")
    return parser.parse_args()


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
    name = unique_run_name(runs_root, base)
    if name != base:
        print(f"[experiments] {base} 已存在，自动使用 {name}")
    return name, False


def main() -> None:
    args = parse_args()
    cfg = build_config(args.model, quick=args.quick, epochs=args.epochs, overrides=args.overrides)
    if args.device:
        cfg["train"]["device"] = args.device
    if args.no_test:
        cfg.setdefault("test", {})["auto_eval"] = False
    analysis_cfg = cfg.setdefault("analysis", {})
    if args.analyze:
        analysis_cfg["auto_features"] = True
    if args.no_features or args.no_analyze:
        analysis_cfg["auto_features"] = False
    if args.no_cost or args.no_analyze:
        analysis_cfg["auto_cost"] = False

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

        feature_splits = analysis_cfg.get("splits") or [analysis_cfg.get("split", "val")]
        for feature_split in feature_splits:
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


if __name__ == "__main__":
    main()
