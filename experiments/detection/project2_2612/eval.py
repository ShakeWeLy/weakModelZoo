"""评估入口：加载 run 的 checkpoint，在指定 split（默认 val / test）上计算指标并保存可视化。

用法（在仓库根目录执行）：
    python experiments/detection/project2_2612/eval.py experiments/detection/project2_2612/runs/YOLO11/<run-name>
    python experiments/detection/project2_2612/eval.py <run_dir> --split test --checkpoint best --no-vis
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from trainer import RunRecorder, build_model, evaluate, resolve_device  # noqa: E402
from trainer.config import ROOT  # noqa: E402
from trainer.criterion import build_criterion  # noqa: E402
from trainer.data import YoloDetDataset, collate_fn, load_dataset_meta  # noqa: E402
from trainer.recorder import read_json  # noqa: E402
from trainer.visualize import plot_metric_curves, plot_results_from_tensorboard, render_detections  # noqa: E402

from src.models.detection.YOLO.box import xywh2xyxy  # noqa: E402
from src.models.detection.YOLO.postprocess import non_max_suppression  # noqa: E402

CURVE_FILENAMES = frozenset({
    "PR_curve.png",
    "F1_curve.png",
    "P_curve.png",
    "R_curve.png",
    "confusion_matrix.png",
    "confusion_matrix_raw.png",
})


def _select_vis_indices(total: int, count: int, vis_seed: int | None) -> list[int]:
    if count <= 0 or total <= 0:
        return []
    k = min(count, total)
    if vis_seed is None:
        return list(range(k))
    return sorted(random.Random(int(vis_seed)).sample(range(total), k))


def _resolve_data_dir(cfg: dict[str, Any]) -> Path:
    path = Path(cfg["dataset"]["data_dir"])
    return path if path.is_absolute() else (ROOT / path).resolve()


def _save_split_visualizations(
    model: torch.nn.Module,
    dataset: YoloDetDataset,
    *,
    device: torch.device,
    img_size: int,
    names: list[str],
    vis_dir: Path,
    vis_num: int,
    vis_seed: int | None,
    vis_conf: float,
    iou_thres: float,
    max_det: int,
    curves: dict[str, Any] | None,
    confusion: np.ndarray | None,
    log: Any,
) -> None:
    vis_dir.mkdir(parents=True, exist_ok=True)
    # 清理旧的样本检测图，避免重跑时旧的连续帧残留
    for existing in vis_dir.glob("*.png"):
        if existing.name not in CURVE_FILENAMES:
            existing.unlink()
    if curves is not None:
        saved = plot_metric_curves(curves, confusion, vis_dir)
        log.info(f"  指标图 {len(saved)} 张 -> {vis_dir}")
    indices = _select_vis_indices(len(dataset), vis_num, vis_seed)
    if not indices:
        return
    for i in indices:
        img_t, lab = dataset[i]
        with torch.no_grad():
            pred, _ = model(img_t[None].to(device).float() / 255.0)
        det = non_max_suppression(pred, vis_conf, iou_thres, max_det)[0].cpu().numpy()
        gt = xywh2xyxy(lab[:, 1:5]).numpy() * img_size
        rgb = img_t.permute(1, 2, 0).numpy()
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
        canvas = render_detections(bgr, gt, det, names, vis_conf)
        cv2.imwrite(str(vis_dir / f"{dataset.paths[i].stem}.png"), canvas)
    log.info(f"  检测可视化 {len(indices)} 张 (seed={vis_seed}) -> {vis_dir}")


def evaluate_run(
    run_dir: Path,
    *,
    device: torch.device | str | None = None,
    splits: list[str] | None = None,
    checkpoint: str | None = None,
    visualize: bool | None = None,
    visualize_num: int | None = None,
    vis_seed: int | None = None,
    num_workers: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate a completed training run on configured splits (e.g. val/test)."""
    rec = RunRecorder.open(Path(run_dir).expanduser().resolve())
    cfg = rec.load_config()
    test_cfg = cfg.get("test", {})
    target_splits = list(splits or test_cfg.get("splits", ["val", "test"]))
    kind = checkpoint or str(test_cfg.get("checkpoint", "best"))
    do_vis = bool(test_cfg.get("save_visualizations", True)) if visualize is None else visualize
    vis_num = int(test_cfg.get("visualize_num", 20) if visualize_num is None else visualize_num)
    resolved_vis_seed = int(test_cfg.get("vis_seed", 42)) if vis_seed is None else int(vis_seed)
    resolved_device = device if isinstance(device, torch.device) else resolve_device(device or test_cfg.get("device"))
    use_amp = bool(cfg.get("train", {}).get("amp", False)) and resolved_device.type == "cuda"

    ckpt_path = rec.checkpoints_dir / f"{kind}.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"未找到 checkpoint: {ckpt_path}")

    log = rec.logger("eval.log")
    results: dict[str, dict[str, Any]] = {}
    summary_eval: dict[str, dict[str, Any]] = {}
    try:
        ckpt = torch.load(ckpt_path, map_location=resolved_device, weights_only=False)
        nc, names, img_size = int(ckpt["nc"]), list(ckpt["names"]), int(ckpt["img_size"])
        model = build_model(cfg, nc).to(resolved_device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        criterion = build_criterion(cfg, model, img_size).to(resolved_device)

        data_dir = _resolve_data_dir(cfg)
        load_dataset_meta(data_dir)
        log.info(f"评估 {rec.name} | checkpoint={kind} (epoch {ckpt.get('epoch')}) | splits={target_splits} | device={resolved_device}")

        is_quick = bool(cfg.get("_meta", {}).get("quick", False))
        cfg_workers = 0 if is_quick else int(cfg["dataset"].get("num_workers", 0))
        if num_workers is not None:
            workers = int(num_workers)
        elif os.name == "nt" and cfg_workers > 0:
            # 远端 Linux config.yaml 常设 num_workers=24，在 Windows spawn 模式下极易卡死
            workers = 0
            log.info(f"[info] Windows 本地评估自动将 num_workers 由 {cfg_workers} 设为 0（可用 --num-workers 覆盖）")
        else:
            workers = cfg_workers
        batch_size = int(cfg["dataset"]["batch_size"])
        conf_thres = float(test_cfg.get("conf_thres", 0.001))
        iou_thres = float(test_cfg.get("iou_thres", 0.6))
        max_det = int(test_cfg.get("max_det", 300))
        vis_conf = float(test_cfg.get("vis_conf_thres", 0.25))

        for split in target_splits:
            img_dir = data_dir / "images" / split
            label_dir = data_dir / "labels" / split
            if not img_dir.is_dir():
                log.warning(f"[warn] 未找到 split={split} 图片目录: {img_dir}，跳过")
                continue

            ds = YoloDetDataset(img_dir, label_dir, img_size, train=False)
            loader = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=workers,
                collate_fn=collate_fn,
                pin_memory=resolved_device.type == "cuda",
            )
            metrics = evaluate(
                model,
                loader,
                resolved_device,
                img_size=img_size,
                names=names,
                criterion=criterion,
                conf_thres=conf_thres,
                iou_thres=iou_thres,
                max_det=max_det,
                use_amp=use_amp,
                with_curves=True,
            )
            curves = metrics.pop("curves", None)
            confusion = metrics.pop("confusion", None)
            results[split] = metrics

            out_dir = rec.predictions_dir / split
            out_dir.mkdir(parents=True, exist_ok=True)
            payload = {"split": split, "checkpoint": kind, "epoch": ckpt.get("epoch"), **metrics}
            (out_dir / "metrics.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            summary_eval[split] = {
                "checkpoint": kind,
                "epoch": ckpt.get("epoch"),
                "num_images": metrics["num_images"],
                "map50": metrics["map50"],
                "map": metrics["map"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                **({"val_loss": metrics["val_loss"]} if "val_loss" in metrics else {}),
            }

            log.info(
                f"[{split}] images={metrics['num_images']} | mAP50={metrics['map50']:.4f} "
                f"mAP50-95={metrics['map']:.4f} P={metrics['precision']:.4f} R={metrics['recall']:.4f}"
                + (f" | loss={metrics['val_loss']:.4f}" if "val_loss" in metrics else "")
            )
            for name, ap in metrics["per_class_ap50"].items():
                log.info(f"  AP50 {name}: {ap:.4f}")

            if do_vis:
                _save_split_visualizations(
                    model,
                    ds,
                    device=resolved_device,
                    img_size=img_size,
                    names=names,
                    vis_dir=out_dir / "visualizations",
                    vis_num=vis_num,
                    vis_seed=resolved_vis_seed,
                    vis_conf=vis_conf,
                    iou_thres=iou_thres,
                    max_det=max_det,
                    curves=curves,
                    confusion=confusion,
                    log=log,
                )

        if do_vis:
            results_png = plot_results_from_tensorboard(rec.tensorboard_dir, rec.run_dir / "results.png")
            if results_png is not None:
                log.info(f"训练结果图 -> {results_png}")

        if summary_eval:
            existing = read_json(rec.summary_path)
            merged_eval = dict(existing.get("eval") or {})
            merged_eval.update(summary_eval)
            by_ckpt = dict(existing.get("eval_by_checkpoint") or {})
            ckpt_eval = dict(by_ckpt.get(kind) or {})
            ckpt_eval.update(summary_eval)
            by_ckpt[kind] = ckpt_eval
            rec.update_summary(eval=merged_eval, eval_by_checkpoint=by_ckpt)
    finally:
        rec.close_logger()
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="训练 run 目录，需包含 config.yaml 与 checkpoints/")
    parser.add_argument("--split", action="append", default=None, help="评估 split，可多次指定（默认读 config test.splits）")
    parser.add_argument("--checkpoint", choices=("best", "last"), default=None)
    parser.add_argument("--no-vis", action="store_true", help="不保存可视化与曲线图")
    parser.add_argument("--vis-seed", type=int, default=None, help="固定随机抽样可视化的种子（默认读 config test.vis_seed=42）")
    parser.add_argument("--num-workers", type=int, default=None, help="覆盖 dataset.num_workers")
    parser.add_argument("--device", default=None, help="推理设备，默认沿用配置")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_run(
        args.run_dir,
        device=args.device,
        splits=args.split,
        checkpoint=args.checkpoint,
        visualize=False if args.no_vis else None,
        vis_seed=args.vis_seed,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
