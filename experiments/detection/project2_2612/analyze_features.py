"""Analyze YOLO11 channel activity, channel similarity, and inter-layer CKA.

Example (run from the repository root)::

    python experiments/detection/project2_2612/analyze_features.py \
        experiments/detection/project2_2612/YOLO11/runs/<run-name> \
        --checkpoint best --split val --max-images 64
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.analysis import (  # noqa: E402
    ActivationCollector,
    channel_similarity,
    channel_statistics,
    linear_cka,
    pooled_features,
)
from trainer.config import ROOT as REPO_ROOT  # noqa: E402
from trainer.data import YoloDetDataset, collate_fn, load_dataset_meta  # noqa: E402
from trainer.models import build_model  # noqa: E402


# Natural stage outputs rather than every internal block.
FEATURE_LAYERS = (
    "backbone.stage3",
    "backbone.stage4",
    "backbone.stage5",
    "neck.c3k2_p3",
    "neck.c3k2_n4",
    "neck.c3k2_n5",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="训练 run 目录，需包含 config.yaml 与 checkpoints/")
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--max-images", type=int, default=64, help="最多分析的图片数")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default=None, help="默认沿用配置；CUDA 不可用时回退 CPU")
    parser.add_argument("--output-dir", type=Path, default=None, help="默认写入 run_dir/feature_analysis/<split>_<checkpoint>")
    parser.add_argument("--pool-size", type=int, default=16, help="特征图池化边长，用于控制分析内存")
    parser.add_argument("--max-observations", type=int, default=100_000)
    parser.add_argument("--corr-threshold", type=float, default=0.9)
    parser.add_argument("--dead-threshold", type=float, default=0.01)
    return parser.parse_args()


def _load_config(path: Path) -> dict[str, Any]:
    import yaml

    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"配置格式错误: {path}")
    return cfg


def _resolve_device(requested: str | None) -> torch.device:
    if requested:
        if requested.startswith("cuda") and not torch.cuda.is_available():
            print(f"[warn] CUDA 不可用，使用 CPU 代替 {requested}")
            return torch.device("cpu")
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _write_channel_csv(path: Path, rows: dict[str, dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(("layer", "channel", "mean", "std", "rms", "active_fraction"))
        for name, row in rows.items():
            stats = row["stats"]
            for channel in range(len(stats["mean"])):
                writer.writerow((
                    name, channel, float(stats["mean"][channel]), float(stats["std"][channel]),
                    float(stats["rms"][channel]), float(stats["active_fraction"][channel]),
                ))


def analyze(args: argparse.Namespace) -> Path:
    run_dir = args.run_dir.expanduser().resolve()
    config_path = run_dir / "config.yaml"
    checkpoint_path = run_dir / "checkpoints" / f"{args.checkpoint}.pth"
    if not config_path.is_file():
        raise FileNotFoundError(f"run 配置不存在: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {checkpoint_path}")
    if min(args.max_images, args.batch_size, args.pool_size, args.max_observations) <= 0:
        raise ValueError("max-images、batch-size、pool-size、max-observations 必须为正数")

    cfg = _load_config(config_path)
    device = _resolve_device(args.device or cfg.get("test", {}).get("device"))
    data_value = Path(cfg["dataset"]["data_dir"])
    data_dir = data_value if data_value.is_absolute() else (REPO_ROOT / data_value).resolve()
    nc, names = load_dataset_meta(data_dir)
    image_size = int(cfg["dataset"]["image_size"])
    dataset = YoloDetDataset(
        data_dir / "images" / args.split,
        data_dir / "labels" / args.split,
        image_size,
        train=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )

    model = build_model(cfg, nc).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    batches: dict[str, list[torch.Tensor]] = {name: [] for name in FEATURE_LAYERS}
    raw_shapes: dict[str, tuple[int, ...]] = {}
    seen = 0
    with ActivationCollector(model, FEATURE_LAYERS, to_cpu=True) as capture, torch.no_grad():
        for images, _targets in loader:
            remaining = args.max_images - seen
            if remaining <= 0:
                break
            images = images[:remaining].to(device, non_blocking=True).float() / 255.0
            model(images)
            seen += images.shape[0]
            for name in FEATURE_LAYERS:
                activation = capture.outputs[name][-1]
                raw_shapes.setdefault(name, tuple(activation.shape[1:]))
                h, w = activation.shape[-2:]
                pooled = F.adaptive_avg_pool2d(
                    activation.float(), (min(args.pool_size, h), min(args.pool_size, w))
                )
                batches[name].append(pooled)
            capture.clear()
            if seen >= args.max_images:
                break
    if seen == 0:
        raise RuntimeError(f"split={args.split} 没有可分析图片: {data_dir}")

    features = {name: torch.cat(values, dim=0) for name, values in batches.items()}
    out_dir = args.output_dir or (run_dir / "feature_analysis" / f"{args.split}_{args.checkpoint}")
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    layer_rows: dict[str, dict[str, Any]] = {}
    cka: dict[str, float | None] = {}
    for name, activation in features.items():
        stats = channel_statistics(activation)
        pearson = channel_similarity(
            activation, method="pearson", max_observations=args.max_observations
        ).numpy()
        cosine = channel_similarity(
            activation, method="cosine", max_observations=args.max_observations
        ).numpy()
        slug = name.replace(".", "_")
        np.save(out_dir / f"{slug}_pearson.npy", pearson)
        np.save(out_dir / f"{slug}_cosine.npy", cosine)
        pairs = pearson[np.triu_indices(pearson.shape[0], k=1)]
        layer_rows[name] = {
            "feature_shape": list(raw_shapes[name]),
            "channels": int(activation.shape[1]),
            "channel_pairs_abs_pearson_above_threshold": int(np.count_nonzero(np.abs(pairs) >= args.corr_threshold)),
            "channel_pairs_total": int(pairs.size),
            "low_activity_channels": int((stats["active_fraction"] < args.dead_threshold).sum()),
            "stats": stats,
        }

    representations = {name: pooled_features(value) for name, value in features.items()}
    layer_names = list(representations)
    for i, left in enumerate(layer_names):
        for right in layer_names[i + 1:]:
            pair = f"{left}__{right}"
            cka[pair] = (
                float(linear_cka(representations[left], representations[right]))
                if seen >= 2 else None
            )

    _write_channel_csv(out_dir / "channel_statistics.csv", layer_rows)
    summary = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "split": args.split,
        "num_images": seen,
        "image_size": image_size,
        "class_names": names,
        "similarity": {
            "pearson_threshold": args.corr_threshold,
            "dead_activity_threshold": args.dead_threshold,
            "max_observations_per_layer": args.max_observations,
        },
        "layers": {
            name: {key: value for key, value in row.items() if key != "stats"}
            for name, row in layer_rows.items()
        },
        "linear_cka": cka,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"分析图片: {seen} | 模型: {cfg['model']['display_name']} | 设备: {device}")
    print(f"分析结果: {out_dir}")
    return out_dir


def analyze_run(
    run_dir: Path,
    *,
    device: torch.device | str | None = None,
    checkpoint: str = "best",
    split: str = "val",
    max_images: int = 64,
) -> Path:
    """Convenience entry point used by ``train.py --analyze``."""
    return analyze(argparse.Namespace(
        run_dir=Path(run_dir),
        checkpoint=checkpoint,
        split=split,
        max_images=max_images,
        batch_size=4,
        num_workers=0,
        device=str(device) if device is not None else None,
        output_dir=None,
        pool_size=16,
        max_observations=100_000,
        corr_threshold=0.9,
        dead_threshold=0.01,
    ))


def main() -> None:
    analyze(parse_args())


if __name__ == "__main__":
    main()
