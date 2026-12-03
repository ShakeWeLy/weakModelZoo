"""Fig.5：EMS 随训练变化（公式 11）。

布局：
  左列 Heterogeneous graph mode | 右列 Homogeneous graph mode
  上行 HBN layer-1               | 下行 HBN layer-2
  红=半球间 Inter，蓝=半球内 Intra；阴影=受试者间 std

用法（仓库根目录）::

  # 1) 先分别训异构 / 同构（建议加长 epoch 曲线更明显）
  conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/train.py \\
      -m hebraingnn --quick -n fig5_hetero_V1
  conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/train.py \\
      -m hebraingnn_homo --quick -n fig5_homo_V1

  # 2) 绘图
  conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/visualize_fig5.py \\
      --hetero-run fig5_hetero_V1 --homo-run fig5_homo_V1

  # 一键冒烟：自动 quick 训练两端并出图
  conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/visualize_fig5.py --quick
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
RUNS_HETERO = PROJECT_DIR / "runs" / "HebrainGNN"
RUNS_HOMO = PROJECT_DIR / "runs" / "HebrainGNN_homo"

# Fig.5 配色：红=Inter，蓝=Intra
COLOR_INTER = "#C44E52"
COLOR_INTRA = "#4C72B0"


def _load_ems(run_dir: Path) -> list[dict]:
    path = run_dir / "ems_history.json"
    if not path.exists():
        # 兼容写在 history.json 里的情况
        hist = run_dir / "history.json"
        if not hist.exists():
            raise FileNotFoundError(f"缺少 EMS 记录: {path}")
        data = json.loads(hist.read_text(encoding="utf-8"))
        ems = data.get("ems")
        if not ems:
            raise FileNotFoundError(f"{hist} 中无 ems 字段，请开启 train.track_ems")
        return ems
    return json.loads(path.read_text(encoding="utf-8"))


def _series(ems_log: list[dict], layer_idx: int, edge: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 epochs, mean, std。"""
    epochs, means, stds = [], [], []
    for rec in ems_log:
        layers = rec.get("layers") or []
        if layer_idx >= len(layers):
            continue
        stat = layers[layer_idx].get(edge) or {}
        epochs.append(int(rec.get("epoch", len(epochs) + 1)))
        means.append(float(stat.get("mean", float("nan"))))
        stds.append(float(stat.get("std", 0.0)))
    return np.asarray(epochs), np.asarray(means), np.asarray(stds)


def _plot_panel(ax, ems_log: list[dict], layer_idx: int, title: str) -> None:
    for edge, color, label in (
        ("inter", COLOR_INTER, "Inter-hemispheric"),
        ("intra", COLOR_INTRA, "Intra-hemispheric"),
    ):
        ep, mu, sd = _series(ems_log, layer_idx, edge)
        if ep.size == 0:
            continue
        ax.plot(ep, mu, color=color, lw=2.0, label=label)
        ax.fill_between(ep, mu - sd, mu + sd, color=color, alpha=0.22, linewidth=0)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Epochs")
    ax.set_ylabel("EMS")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8, loc="best")


def plot_fig5(
    hetero_ems: list[dict],
    homo_ems: list[dict],
    *,
    out_path: Path,
    dpi: int = 160,
) -> Path:
    """2×2：行=layer1/2，列=hetero/homo。"""
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2), sharex=False, sharey=False)
    _plot_panel(axes[0, 0], hetero_ems, 0, "Heterogeneous | HBN Layer-1")
    _plot_panel(axes[0, 1], homo_ems, 0, "Homogeneous | HBN Layer-1")
    _plot_panel(axes[1, 0], hetero_ems, 1, "Heterogeneous | HBN Layer-2")
    _plot_panel(axes[1, 1], homo_ems, 1, "Homogeneous | HBN Layer-2")
    fig.suptitle("Fig.5  EMS dynamics (Eq. 11)", fontsize=13, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _resolve_run(root: Path, name: str) -> Path:
    p = root / name
    if not p.exists():
        raise FileNotFoundError(f"找不到 run: {p}")
    return p


def _run_quick_pair(device: str = "cpu") -> tuple[Path, Path]:
    """一键 quick 训练异构+同构，返回 run 目录。"""
    py = sys.executable
    train = str(PROJECT_DIR / "train.py")
    hetero_name = "fig5_hetero_quick_V1"
    homo_name = "fig5_homo_quick_V1"
    cmds = [
        [
            py,
            train,
            "-m",
            "hebraingnn",
            "--quick",
            "--device",
            device,
            "-n",
            hetero_name,
            "--set",
            "hyperparameters.num_epochs=3",
            "--set",
            "train.stage1_epochs=3",
            "--set",
            "train.track_ems=true",
        ],
        [
            py,
            train,
            "-m",
            "hebraingnn_homo",
            "--quick",
            "--device",
            device,
            "-n",
            homo_name,
            "--set",
            "hyperparameters.num_epochs=3",
            "--set",
            "train.stage1_epochs=3",
            "--set",
            "train.track_ems=true",
        ],
    ]
    for cmd in cmds:
        print("[fig5] ", " ".join(cmd))
        subprocess.check_call(cmd, cwd=str(PROJECT_DIR.parents[2]))
    return RUNS_HETERO / hetero_name, RUNS_HOMO / homo_name


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hetero-run", default=None, help="异构 run 名（在 runs/HebrainGNN/ 下）")
    p.add_argument("--homo-run", default=None, help="同构 run 名（在 runs/HebrainGNN_homo/ 下）")
    p.add_argument("--hetero-dir", default=None, help="异构 run 绝对/相对路径（覆盖 --hetero-run）")
    p.add_argument("--homo-dir", default=None, help="同构 run 路径")
    p.add_argument("--out", default=None, help="输出图片路径；默认写到异构 run 的 figures/fig5_ems.png")
    p.add_argument("--quick", action="store_true", help="自动 quick 训练两端并出图")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dpi", type=int, default=160)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        hetero_dir, homo_dir = _run_quick_pair(device=args.device)
    else:
        if args.hetero_dir:
            hetero_dir = Path(args.hetero_dir)
        elif args.hetero_run:
            hetero_dir = _resolve_run(RUNS_HETERO, args.hetero_run)
        else:
            raise SystemExit("请提供 --hetero-run / --hetero-dir，或使用 --quick")
        if args.homo_dir:
            homo_dir = Path(args.homo_dir)
        elif args.homo_run:
            homo_dir = _resolve_run(RUNS_HOMO, args.homo_run)
        else:
            raise SystemExit("请提供 --homo-run / --homo-dir，或使用 --quick")

    hetero_ems = _load_ems(hetero_dir)
    homo_ems = _load_ems(homo_dir)
    out = Path(args.out) if args.out else (hetero_dir / "figures" / "fig5_ems.png")
    path = plot_fig5(hetero_ems, homo_ems, out_path=out, dpi=args.dpi)
    print(f"[fig5] saved → {path}")


if __name__ == "__main__":
    main()
