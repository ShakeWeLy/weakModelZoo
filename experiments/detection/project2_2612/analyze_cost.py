"""Report YOLO11 module parameters, FLOPs estimates, and repeated latency."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import torch

PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.analysis import measure_module_cost  # noqa: E402
from trainer.models import build_model  # noqa: E402


# Backbone stem is the first downsampling stage in this YOLO11 implementation.
COST_MODULES = (
    ("Backbone", "backbone", "group"),
    ("Neck", "neck", "group"),
    ("Detect Head", "detect", "group"),
    ("Backbone/stage1 (stem)", "backbone.stem", "stage"),
    ("Backbone/stage2", "backbone.stage2", "stage"),
    ("Backbone/stage3", "backbone.stage3", "stage"),
    ("Backbone/stage4", "backbone.stage4", "stage"),
    ("Backbone/stage5", "backbone.stage5", "stage"),
    ("Backbone/stage5/conv", "backbone.stage5.0", "stage5_block"),
    ("Backbone/stage5/c3k2", "backbone.stage5.1", "stage5_block"),
    ("Backbone/stage5/sppf", "backbone.stage5.2", "stage5_block"),
    ("Backbone/stage5/c2psa", "backbone.stage5.3", "stage5_block"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="包含 config.yaml 和 checkpoints/ 的训练 run")
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--image-size", type=int, default=None, help="默认采用该 run 的 dataset.image_size")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default=None, help="默认优先 CUDA，否则 CPU")
    parser.add_argument("--runs", type=int, default=3, help="独立计时轮数，默认 3")
    parser.add_argument("--warmup", type=int, default=3, help="每轮预热次数")
    parser.add_argument("--iterations", type=int, default=10, help="每轮计时前向次数")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def _load_config(path: Path) -> dict[str, Any]:
    import yaml

    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"配置格式错误: {path}")
    return config


def _resolve_device(requested: str | None) -> torch.device:
    if requested:
        if requested.startswith("cuda") and not torch.cuda.is_available():
            print(f"[warn] CUDA 不可用，使用 CPU 代替 {requested}")
            return torch.device("cpu")
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _capture_inputs(model: torch.nn.Module, image: torch.Tensor) -> dict[str, tuple[Any, ...]]:
    modules = dict(model.named_modules())
    missing = [name for _, name, _ in COST_MODULES if name not in modules]
    if missing:
        raise KeyError(f"模型结构缺少目标模块: {', '.join(missing)}")
    captured: dict[str, tuple[Any, ...]] = {}
    handles = []
    for _, name, _ in COST_MODULES:
        def save_input(_module, inputs, module_name=name):
            captured[module_name] = inputs

        handles.append(modules[name].register_forward_pre_hook(save_input))
    try:
        with torch.inference_mode():
            model(image)
    finally:
        for handle in handles:
            handle.remove()
    return captured


def analyze(args: argparse.Namespace) -> Path:
    run_dir = args.run_dir.expanduser().resolve()
    config_path = run_dir / "config.yaml"
    checkpoint_path = run_dir / "checkpoints" / f"{args.checkpoint}.pth"
    if not config_path.is_file():
        raise FileNotFoundError(f"run 配置不存在: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {checkpoint_path}")
    if args.batch_size <= 0 or args.runs <= 0 or args.warmup < 0 or args.iterations <= 0:
        raise ValueError("batch-size/runs/iterations 必须为正数，warmup 不能为负数")

    cfg = _load_config(config_path)
    device = _resolve_device(args.device)
    image_size = int(args.image_size or cfg["dataset"]["image_size"])
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(cfg, int(state.get("nc", cfg.get("dataset", {}).get("nc", 80))))
    model.load_state_dict(state["model"])
    model.to(device).eval()

    image = torch.zeros(args.batch_size, 3, image_size, image_size, device=device)
    inputs = _capture_inputs(model, image)
    modules = dict(model.named_modules())
    results: list[dict[str, Any]] = []
    for label, module_name, kind in COST_MODULES:
        print(f"分析模块: {label}")
        result = measure_module_cost(
            modules[module_name],
            inputs[module_name],
            runs=args.runs,
            warmup=args.warmup,
            iterations=args.iterations,
            device=device,
        )
        results.append({"label": label, "module": module_name, "kind": kind, **result})

    out_dir = args.output_dir or (
        run_dir / "module_cost" / f"{args.checkpoint}_img{image_size}_b{args.batch_size}"
    )
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = (
        "label", "module", "kind", "parameters_total", "parameters_trainable",
        "estimated_flops_per_forward", "latency_mean_ms", "latency_std_ms", "latency_runs_ms",
    )
    with (out_dir / "module_cost.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({key: json.dumps(row[key]) if key == "latency_runs_ms" else row[key] for key in fields})

    summary = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "model": cfg.get("model", {}).get("display_name"),
        "device": str(device),
        "input_shape": list(image.shape),
        "independent_runs": args.runs,
        "warmup_iterations": args.warmup,
        "timed_iterations_per_run": args.iterations,
        "flops_note": "PyTorch Profiler estimate; unsupported operators may be omitted.",
        "parameter_note": "Backbone/Neck/Detect Head rows include their child modules, and Backbone/stage5 includes its stage5_block rows; do not sum parent and child rows.",
        "modules": results,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"复杂度报告: {out_dir}")
    return out_dir


def analyze_run(
    run_dir: Path,
    *,
    device: torch.device | str | None = None,
    checkpoint: str = "best",
    image_size: int | None = None,
    batch_size: int = 1,
    runs: int = 3,
    warmup: int = 3,
    iterations: int = 10,
) -> Path:
    """Convenience entry point used by ``train.py``."""
    return analyze(argparse.Namespace(
        run_dir=Path(run_dir),
        checkpoint=checkpoint,
        image_size=image_size,
        batch_size=batch_size,
        device=str(device) if device is not None else None,
        runs=runs,
        warmup=warmup,
        iterations=iterations,
        output_dir=None,
    ))


def main() -> None:
    analyze(parse_args())


if __name__ == "__main__":
    main()
