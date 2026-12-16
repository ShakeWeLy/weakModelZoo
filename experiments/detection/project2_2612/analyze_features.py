"""Analyze YOLO11 channel activity, channel similarity, and inter-layer CKA.

Example (run from the repository root)::

    python experiments/detection/project2_2612/analyze_features.py \
        experiments/detection/project2_2612/runs/YOLO11/<run-name> \
        --checkpoint best --split val --max-images 64
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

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
    spatial_statistics,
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


def _resolve_feature_layers(model: torch.nn.Module) -> tuple[str, ...]:
    modules = {name: mod for name, mod in model.named_modules() if mod is not None}
    layers = [name for name in FEATURE_LAYERS if name in modules]
    if "neck.c3k2_n4" not in modules and "neck.c3k2_p4" in modules:
        p3_idx = layers.index("neck.c3k2_p3") if "neck.c3k2_p3" in layers else len(layers)
        layers.insert(p3_idx, "neck.c3k2_p4")
    if "neck.p2_lce" in modules and "neck.p2_lce" not in layers:
        layers.append("neck.p2_lce")
    if "neck.p2_sem_gate" in modules and "neck.p2_sem_gate" not in layers:
        layers.append("neck.p2_sem_gate")
    if "neck.p2_sam" in modules and "neck.p2_sam" not in layers:
        layers.append("neck.p2_sam")
    if "neck.p2_to_p3" in modules and "neck.p2_to_p3" not in layers:
        layers.append("neck.p2_to_p3")
    if "neck.c3k2_p2" in modules:
        if "backbone.stage2" in modules and "backbone.stage2" not in layers:
            layers.insert(0, "backbone.stage2")
        if "neck.c3k2_p2" not in layers:
            layers.append("neck.c3k2_p2")
    if "neck.c3k2_n3" in modules and "neck.c3k2_n3" not in layers:
        layers.append("neck.c3k2_n3")
    return tuple(layers)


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
    parser.add_argument("--visualize-images", type=int, default=8, help="每层最多保存多少张空间响应叠加图")
    parser.add_argument("--seed", type=int, default=42, help="固定随机抽样种子，避免只取最前面的连续相似帧")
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


def _write_spatial_csv(path: Path, rows: dict[str, list[dict[str, Any]]]) -> None:
    columns = ("layer", "image", "normalized_entropy", "coverage", "top_fraction_energy", "center_x", "center_y")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for layer, images in rows.items():
            for image in images:
                writer.writerow({"layer": layer, **image})


def _save_spatial_overlay(
    image_rgb: np.ndarray,
    energy_map: np.ndarray,
    boxes: np.ndarray,
    path: Path,
) -> None:
    """Save an RMS feature-energy heatmap blended with the letterboxed RGB image."""
    heat = np.asarray(energy_map, dtype=np.float32)
    lo, hi = float(np.percentile(heat, 1)), float(np.percentile(heat, 99.5))
    if hi - lo > 1e-8:
        heat = np.clip((heat - lo) / (hi - lo), 0.0, 1.0)
    else:
        heat = np.zeros_like(heat)
    heat_u8 = np.asarray(heat * 255, dtype=np.uint8)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    heat_rgb = cv2.resize(heat_rgb, (image_rgb.shape[1], image_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    overlay = cv2.addWeighted(image_rgb, 0.5, heat_rgb, 0.5, 0.0)
    height, width = image_rgb.shape[:2]
    for _cls, xc, yc, bw, bh in boxes:
        x1 = int((xc - bw / 2) * width)
        y1 = int((yc - bh / 2) * height)
        x2 = int((xc + bw / 2) * width)
        y2 = int((yc + bh / 2) * height)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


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
    if args.visualize_images < 0:
        raise ValueError("visualize-images 不能为负数")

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
    sample_seed = int(getattr(args, "seed", 42))
    sample_count = min(args.max_images, len(dataset))
    rng = random.Random(sample_seed)
    sampled_indices = sorted(rng.sample(range(len(dataset)), sample_count))
    vis_count = min(args.visualize_images, sample_count)
    vis_local_indices = (
        set(random.Random(sample_seed).sample(range(sample_count), vis_count))
        if vis_count > 0
        else set()
    )
    sampled_dataset = Subset(dataset, sampled_indices)
    loader = DataLoader(
        sampled_dataset,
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

    feature_layers = _resolve_feature_layers(model)
    batches: dict[str, list[torch.Tensor]] = {name: [] for name in feature_layers}
    raw_shapes: dict[str, tuple[int, ...]] = {}
    spatial_rows: dict[str, list[dict[str, Any]]] = {name: [] for name in feature_layers}
    spatial_previews: dict[str, list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]] = {
        name: [] for name in feature_layers
    }
    seen = 0
    with ActivationCollector(model, feature_layers, to_cpu=True) as capture, torch.no_grad():
        for images, targets in loader:
            remaining = args.max_images - seen
            if remaining <= 0:
                break
            image_u8 = images[:remaining]
            images = image_u8.to(device, non_blocking=True).float() / 255.0
            model(images)
            batch_start = seen
            seen += images.shape[0]
            for name in feature_layers:
                activation = capture.outputs[name][-1]
                raw_shapes.setdefault(name, tuple(activation.shape[1:]))
                spatial = spatial_statistics(activation)
                heatmaps = spatial["energy_map"].numpy()
                for local_index in range(images.shape[0]):
                    sample_pos = batch_start + local_index
                    orig_index = sampled_indices[sample_pos]
                    image_name = dataset.paths[orig_index].name
                    row = {
                        "image": image_name,
                        "normalized_entropy": float(spatial["normalized_entropy"][local_index]),
                        "coverage": float(spatial["coverage"][local_index]),
                        "top_fraction_energy": float(spatial["top_fraction_energy"][local_index]),
                        "center_x": float(spatial["center_x"][local_index]),
                        "center_y": float(spatial["center_y"][local_index]),
                    }
                    spatial_rows[name].append(row)
                    if local_index < images.shape[0] and sample_pos in vis_local_indices:
                        image_targets = targets[targets[:, 0] == local_index, 1:].cpu().numpy()
                        spatial_previews[name].append((
                            image_name,
                            image_u8[local_index].permute(1, 2, 0).numpy(),
                            heatmaps[local_index],
                            image_targets,
                        ))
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

    for layer, previews in spatial_previews.items():
        slug = layer.replace(".", "_")
        layer_vis_dir = out_dir / "spatial_heatmaps" / slug
        if layer_vis_dir.is_dir():
            for stale in layer_vis_dir.glob("*.png"):
                stale.unlink()
        for image_name, image_rgb, heatmap, boxes in previews:
            _save_spatial_overlay(
                image_rgb,
                heatmap,
                boxes,
                layer_vis_dir / f"{Path(image_name).stem}.png",
            )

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
    _write_spatial_csv(out_dir / "spatial_statistics.csv", spatial_rows)
    spatial_summary = {}
    for layer, rows in spatial_rows.items():
        spatial_summary[layer] = {
            metric: float(np.mean([row[metric] for row in rows]))
            for metric in ("normalized_entropy", "coverage", "top_fraction_energy", "center_x", "center_y")
        }
    summary = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "split": args.split,
        "num_images": seen,
        "sample_seed": sample_seed,
        "visualized_images": sorted(
            dataset.paths[sampled_indices[idx]].name for idx in vis_local_indices
        ),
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
        "spatial_response": {
            "energy_map": "sqrt(mean(channel_activation ** 2))",
            "coverage_relative_threshold": 0.5,
            "top_fraction": 0.1,
            "layer_means": spatial_summary,
        },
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
    seed: int = 42,
    visualize_images: int = 8,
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
        visualize_images=visualize_images,
        seed=seed,
    ))


def main() -> None:
    analyze(parse_args())


if __name__ == "__main__":
    main()
