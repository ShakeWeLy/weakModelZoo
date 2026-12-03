"""Fig.6 + Table2：预训练 vs Scratch（及 SSL）在不同训练集比例下的 F1/AUC。

Fig.6
  横轴 train_ratio ∈ [0.5, 0.9]
  左 F1 / 右 AUC
  红=HebrainGNN（full），蓝=HebrainGNN-Scratch
  红色阴影=两者差距；标注相对提升率 (full-scratch)/scratch

Table2 相关行
  full / scratch / ssl 在固定比例下的四项指标对比

用法::

  conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/visualize_fig6.py --quick
  conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/visualize_fig6.py \\
      --ratios 0.5,0.6,0.7,0.8,0.9 --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR.parents[2]))

from trainer import RunRecorder, TwoStageTrainer, build_config, model_output_dir, resolve_device  # noqa: E402

COLOR_FULL = "#C44E52"      # 红：有预训练
COLOR_SCRATCH = "#4C72B0"   # 蓝：无预训练
SHADE = "#C44E52"


def _parse_ratios(raw: str) -> list[float]:
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError("ratios 为空")
    return vals


def _run_one(
    *,
    model_key: str,
    mode: str,
    train_ratio: float,
    quick: bool,
    device: str,
    epochs: int | None,
    stage1_epochs: int | None,
    run_tag: str,
    track_ems: bool = False,
) -> dict[str, Any]:
    overrides = [
        f"train.mode={mode}",
        f"dataset.train_ratio={train_ratio}",
        f"train.track_ems={'true' if track_ems else 'false'}",
        f"train.device={device}",
    ]
    if mode == "scratch":
        overrides.append("train.pretraining=false")
    elif mode in {"full", "ssl"}:
        overrides.append("train.pretraining=true")
    if quick:
        # Fig.6 需要两类标签与足够样本；覆盖 global.[quick] 过小设置
        overrides.extend(
            [
                "dataset.num_samples=48",
                "dataset.batch_size=8",
                "dataset.num_nodes=40",
                "train.limit_batches=0",
            ]
        )

    cfg = build_config(
        model_key,
        quick=quick,
        epochs=epochs,
        overrides=overrides,
    )
    if stage1_epochs is not None:
        cfg["train"]["stage1_epochs"] = int(stage1_epochs)
    cfg["train"]["mode"] = mode
    cfg["dataset"]["train_ratio"] = float(train_ratio)

    runs_root = model_output_dir(cfg)
    name = f"{run_tag}_{mode}_r{train_ratio:.1f}_V1"
    cfg["experiments"]["name"] = name
    device_t = resolve_device(cfg["train"].get("device"))
    recorder = RunRecorder.create(runs_root, name, cfg, overwrite=True)
    summary = TwoStageTrainer(cfg, recorder, device_t).fit()
    return {
        "mode": mode,
        "train_ratio": float(train_ratio),
        "run_dir": str(recorder.run_dir),
        "val": summary.get("best_val") or {},
    }


def collect_fig6_curves(
    ratios: list[float],
    *,
    quick: bool,
    device: str,
    epochs: int | None,
    stage1_epochs: int | None,
    run_tag: str,
) -> dict[str, list[dict[str, Any]]]:
    """对每个 ratio 跑 full 与 scratch。"""
    out: dict[str, list[dict[str, Any]]] = {"full": [], "scratch": []}
    for r in ratios:
        print(f"\n===== Fig.6 ratio={r:.1f} | full =====")
        out["full"].append(
            _run_one(
                model_key="hebraingnn",
                mode="full",
                train_ratio=r,
                quick=quick,
                device=device,
                epochs=epochs,
                stage1_epochs=stage1_epochs,
                run_tag=run_tag,
            )
        )
        print(f"\n===== Fig.6 ratio={r:.1f} | scratch =====")
        out["scratch"].append(
            _run_one(
                model_key="hebraingnn_scratch",
                mode="scratch",
                train_ratio=r,
                quick=quick,
                device=device,
                epochs=epochs,
                stage1_epochs=0,
                run_tag=run_tag,
            )
        )
    return out


def collect_table2(
    *,
    train_ratio: float,
    quick: bool,
    device: str,
    epochs: int | None,
    stage1_epochs: int | None,
    run_tag: str,
) -> list[dict[str, Any]]:
    """Table2 三行：full / scratch / ssl。"""
    rows = []
    for mode, model_key in (
        ("full", "hebraingnn"),
        ("scratch", "hebraingnn_scratch"),
        ("ssl", "hebraingnn_ssl"),
    ):
        print(f"\n===== Table2 mode={mode} ratio={train_ratio:.1f} =====")
        rows.append(
            _run_one(
                model_key=model_key,
                mode=mode,
                train_ratio=train_ratio,
                quick=quick,
                device=device,
                epochs=epochs,
                stage1_epochs=stage1_epochs if mode != "scratch" else 0,
                run_tag=f"{run_tag}_table2",
            )
        )
    return rows


def _metric_series(rows: list[dict[str, Any]], key: str) -> tuple[np.ndarray, np.ndarray]:
    xs = np.asarray([r["train_ratio"] for r in rows], dtype=float)
    ys = np.asarray([float(r["val"].get(key, float("nan"))) for r in rows], dtype=float)
    return xs, ys


def plot_fig6(curves: dict[str, list[dict[str, Any]]], out_path: Path, *, dpi: int = 160) -> Path:
    """左 F1 / 右 AUC；红 full、蓝 scratch；阴影=差距 + 相对提升标注。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    panels = (("f1", "F1-score"), ("auc", "AUC"))

    for ax, (metric, ylabel) in zip(axes, panels):
        x_f, y_f = _metric_series(curves["full"], metric)
        x_s, y_s = _metric_series(curves["scratch"], metric)
        # 对齐 ratio
        order = np.argsort(x_f)
        x = x_f[order]
        y_full = y_f[order]
        # scratch 按相同 ratio 重排
        s_map = {float(r["train_ratio"]): float(r["val"].get(metric, float("nan"))) for r in curves["scratch"]}
        y_scratch = np.asarray([s_map[float(xi)] for xi in x], dtype=float)

        ax.plot(x, y_full, "-o", color=COLOR_FULL, lw=2.2, markersize=6, label="HebrainGNN")
        ax.plot(x, y_scratch, "-s", color=COLOR_SCRATCH, lw=2.2, markersize=6, label="HebrainGNN-Scratch")
        ax.fill_between(x, y_scratch, y_full, color=SHADE, alpha=0.18, linewidth=0)

        for xi, yi_f, yi_s in zip(x, y_full, y_scratch):
            gap = yi_f - yi_s
            rel = (gap / abs(yi_s) * 100.0) if abs(yi_s) > 1e-8 else float("nan")
            mid = 0.5 * (yi_f + yi_s)
            if np.isfinite(rel):
                ax.annotate(
                    f"{rel:+.1f}%",
                    xy=(xi, mid),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=COLOR_FULL,
                )

        ax.set_xlabel("Training set ratio")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=9, loc="best")

    fig.suptitle("Fig.6  Pretrain vs Scratch under limited labels", fontsize=13, y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def print_table2(rows: list[dict[str, Any]]) -> None:
    keys = ("accuracy", "f1", "sensitivity", "auc")
    print("\n==== Table2-style (synthetic) ====")
    print(f"{'Setting':<22} " + " ".join(f"{k:>10}" for k in keys))
    name_map = {
        "full": "HebrainGNN",
        "scratch": "HebrainGNN-Scratch",
        "ssl": "HebrainGNN-SSL",
    }
    for r in rows:
        vals = []
        for k in keys:
            v = r["val"].get(k, float("nan"))
            vals.append(f"{v:10.2%}" if np.isfinite(v) else f"{'nan':>10}")
        print(f"{name_map.get(r['mode'], r['mode']):<22} " + " ".join(vals))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ratios", default="0.5,0.6,0.7,0.8,0.9", help="训练集比例列表")
    p.add_argument("--table2-ratio", type=float, default=0.8, help="Table2 固定比例")
    p.add_argument("--skip-table2", action="store_true")
    p.add_argument("--skip-fig6", action="store_true")
    p.add_argument("--quick", action="store_true", help="使用 [quick] 配置并缩短扫点")
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=None, help="Stage2 / SSL 轮数")
    p.add_argument("--stage1-epochs", type=int, default=None)
    p.add_argument("--out", default=None, help="Fig.6 输出路径")
    p.add_argument("--run-tag", default="fig6")
    p.add_argument("--dpi", type=int, default=160)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ratios = _parse_ratios(args.ratios)
    if args.quick:
        # 冒烟：少点、少 epoch
        if args.ratios == "0.5,0.6,0.7,0.8,0.9":
            ratios = [0.5, 0.7, 0.9]
        epochs = args.epochs if args.epochs is not None else 3
        stage1 = args.stage1_epochs if args.stage1_epochs is not None else 2
    else:
        epochs = args.epochs
        stage1 = args.stage1_epochs

    out_root = PROJECT_DIR / "runs" / "HebrainGNN" / f"{args.run_tag}_summary"
    out_root.mkdir(parents=True, exist_ok=True)

    fig6_data = None
    if not args.skip_fig6:
        fig6_data = collect_fig6_curves(
            ratios,
            quick=args.quick,
            device=args.device,
            epochs=epochs,
            stage1_epochs=stage1,
            run_tag=args.run_tag,
        )
        (out_root / "fig6_curves.json").write_text(
            json.dumps(fig6_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        out_png = Path(args.out) if args.out else (out_root / "figures" / "fig6_pretrain_vs_scratch.png")
        path = plot_fig6(fig6_data, out_png, dpi=args.dpi)
        print(f"[fig6] saved → {path}")

    if not args.skip_table2:
        rows = collect_table2(
            train_ratio=float(args.table2_ratio),
            quick=args.quick,
            device=args.device,
            epochs=epochs,
            stage1_epochs=stage1,
            run_tag=args.run_tag,
        )
        (out_root / "table2_rows.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print_table2(rows)

    print(f"[done] summary_dir={out_root}")


if __name__ == "__main__":
    main()
