"""预测 / 评估入口。

用法::

    conda run -n py312 python experiments/classification/project3_2612_HebrainGNN/analyze.py \\
        -m hebraingnn -n 001_HebrainGNN_V1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trainer import available_models, build_config, model_output_dir, resolve_device  # noqa: E402
from trainer.data import build_dataloader  # noqa: E402
from trainer.metrics import compute_classification_metrics  # noqa: E402
from trainer.models import build_model  # noqa: E402
from trainer.trainer import _move_batch  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-m", "--model", required=True, help=f"模型配置名；可选: {', '.join(available_models())}")
    parser.add_argument("-n", "--name", required=True, help="run 名称，如 001_HebrainGNN_V1")
    parser.add_argument("--split", default="val", help="评估 split")
    parser.add_argument("--checkpoint", default="best", choices=["best", "last"])
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def _load_run_cfg(run_dir: Path, model: str) -> dict:
    """优先读 run 内 config.json（含 --quick / --set 后的真实超参）。"""
    saved = run_dir / "config.json"
    if saved.exists():
        return json.loads(saved.read_text(encoding="utf-8"))
    return build_config(model)


def main() -> None:
    args = parse_args()
    # 先用默认配置定位 runs/<display_name>/
    probe_cfg = build_config(args.model)
    runs_root = model_output_dir(probe_cfg)
    run_dir = runs_root / args.name
    if not run_dir.exists():
        raise FileNotFoundError(f"找不到 run: {run_dir}")

    cfg = _load_run_cfg(run_dir, args.model)
    ckpt_path = run_dir / "checkpoints" / f"{args.checkpoint}.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"找不到 checkpoint: {ckpt_path}")

    device = resolve_device(args.device or cfg.get("train", {}).get("device"))
    model = build_model(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "model" not in ckpt:
        raise KeyError(f"{ckpt_path} 不含 model state_dict")
    model.load_state_dict(ckpt["model"])

    loader = build_dataloader(cfg, split=args.split)
    model.eval()
    all_logits, all_y = [], []
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            logits = model(
                batch["X"],
                batch["adj_list"],
                batch["edge_weight_list"],
                batch["mask_left"],
                batch["mask_right"],
            )
            all_logits.append(logits)
            all_y.append(batch["y"])
    logits = torch.cat(all_logits, dim=0)
    y = torch.cat(all_y, dim=0)
    metrics = compute_classification_metrics(logits, y, criterion=torch.nn.CrossEntropyLoss())
    print(
        json.dumps(
            {
                "run": args.name,
                "split": args.split,
                "checkpoint": args.checkpoint,
                "metrics": metrics,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
