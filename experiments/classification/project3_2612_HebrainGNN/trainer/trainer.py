"""两阶段训练器：Stage1 对比预训练 + Stage2 监督分类。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn

from .config import ROOT
from .data import build_datamodule
from .metrics import compute_classification_metrics
from .models import build_model
from .optim import build_optimizer


def _record_ems(model, loader, device, *, limit: int, stage: str, epoch: int) -> dict:
    from src.models.graph.HebrainGNN.ems import evaluate_ems_loader  # noqa: WPS433

    stats = evaluate_ems_loader(
        model, loader, device, limit_batches=limit, move_batch=_move_batch
    )
    return {"stage": stage, "epoch": epoch, "layers": stats["layers"]}


def resolve_device(requested: str | None = None) -> torch.device:
    req = (requested or "cuda").lower()
    if req.startswith("cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _move_batch(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        elif isinstance(v, list):
            out[k] = [t.to(device) if isinstance(t, torch.Tensor) else t for t in v]
        else:
            out[k] = v
    return out


class TwoStageTrainer:
    """HebrainGNN Stage1（MI 对比）+ Stage2（读出分类）。"""

    def __init__(self, cfg: Mapping[str, Any], recorder: Any, device: torch.device):
        self.cfg = cfg
        self.recorder = recorder
        self.device = device
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))

    def fit(self) -> dict[str, Any]:
        from src.loss.self_supervised import MIContrastiveLoss  # noqa: WPS433

        cfg = self.cfg
        train_cfg = cfg["train"]
        seed = int(train_cfg.get("seed", 0))
        torch.manual_seed(seed)

        # 落盘合并配置（json，避免强依赖 PyYAML）
        config_path = Path(self.recorder.run_dir) / "config.json"
        config_path.write_text(
            json.dumps(dict(cfg), indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )

        model = build_model(cfg).to(self.device)
        loaders = build_datamodule(cfg)
        train_loader = loaders["train"]
        val_loader = loaders["val"]

        hidden_dim = int(cfg["model"]["params"].get("hidden_dim", 64))
        mi_loss = MIContrastiveLoss(hidden_dim, K=int(train_cfg.get("neg_k", 8))).to(self.device)
        ce = nn.CrossEntropyLoss()

        history: dict[str, list] = {
            "stage1_loss": [],
            "stage2_train": [],
            "stage2_val": [],
            "ems": [],  # 公式(11) Fig.5
        }
        limit = int(train_cfg.get("limit_batches", 0) or 0)
        track_ems = bool(train_cfg.get("track_ems", True))
        ems_epoch_global = 0

        # ---------- Stage 1 ----------
        if bool(train_cfg.get("pretraining", True)):
            model.set_encoder_trainable(True)
            opt1 = build_optimizer(
                list(model.hbn.parameters()) + list(model.ucn.parameters()) + list(mi_loss.parameters()),
                cfg,
            )
            stage1_epochs = int(train_cfg.get("stage1_epochs", 1))
            for ep in range(stage1_epochs):
                model.train()
                mi_loss.train()
                losses = []
                for bi, batch in enumerate(train_loader):
                    if limit and bi >= limit:
                        break
                    batch = _move_batch(batch, self.device)
                    opt1.zero_grad(set_to_none=True)
                    Z, h_list, _ = model.encode(
                        batch["X"],
                        batch["adj_list"],
                        batch["edge_weight_list"],
                        batch["mask_left"],
                        batch["mask_right"],
                    )
                    loss = mi_loss(Z, h_list, batch["mask_left"], batch["mask_right"])
                    loss.backward()
                    opt1.step()
                    losses.append(float(loss.item()))
                mean_l = sum(losses) / max(len(losses), 1)
                history["stage1_loss"].append(mean_l)
                ems_epoch_global += 1
                if track_ems:
                    ems_rec = _record_ems(
                        model, train_loader, self.device, limit=limit, stage="stage1", epoch=ems_epoch_global
                    )
                    history["ems"].append(ems_rec)
                    l0 = ems_rec["layers"][0] if ems_rec["layers"] else {}
                    print(
                        f"[Stage1] epoch {ep + 1}/{stage1_epochs}  L={mean_l:.4f}  "
                        f"EMS_intra={l0.get('intra', {}).get('mean', float('nan')):.4f}  "
                        f"EMS_inter={l0.get('inter', {}).get('mean', float('nan')):.4f}"
                    )
                else:
                    print(f"[Stage1] epoch {ep + 1}/{stage1_epochs}  L={mean_l:.4f}")

            torch.save(
                {
                    "hbn": model.hbn.state_dict(),
                    "ucn": model.ucn.state_dict(),
                    "disc": mi_loss.state_dict(),
                },
                self.recorder.checkpoints_dir / "pretrain_last.pth",
            )

        # ---------- Stage 2 ----------
        freeze = bool(train_cfg.get("freeze_encoders", False))
        model.set_encoder_trainable(not freeze)
        if freeze:
            opt2 = build_optimizer(
                list(model.readout.parameters()) + list(model.classifier.parameters()),
                cfg,
            )
        else:
            opt2 = build_optimizer(model, cfg)

        stage2_epochs = int(cfg["hyperparameters"].get("num_epochs", 1))
        best_val = float("inf")
        best_metrics: dict[str, float] = {}

        for ep in range(stage2_epochs):
            model.train()
            train_losses = []
            for bi, batch in enumerate(train_loader):
                if limit and bi >= limit:
                    break
                batch = _move_batch(batch, self.device)
                opt2.zero_grad(set_to_none=True)
                logits = model(
                    batch["X"],
                    batch["adj_list"],
                    batch["edge_weight_list"],
                    batch["mask_left"],
                    batch["mask_right"],
                )
                loss = ce(logits, batch["y"])
                loss.backward()
                clip = float(train_cfg.get("grad_clip_norm", 0.0) or 0.0)
                if clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt2.step()
                train_losses.append(float(loss.item()))

            train_loss = sum(train_losses) / max(len(train_losses), 1)
            val_metrics = self._evaluate(model, val_loader, ce, limit=limit)
            history["stage2_train"].append({"loss": train_loss})
            history["stage2_val"].append(val_metrics)
            ems_epoch_global += 1
            if track_ems:
                ems_rec = _record_ems(
                    model, train_loader, self.device, limit=limit, stage="stage2", epoch=ems_epoch_global
                )
                history["ems"].append(ems_rec)
            print(
                f"[Stage2] epoch {ep + 1}/{stage2_epochs}  "
                f"train_loss={train_loss:.4f}  val_loss={val_metrics.get('loss', float('nan')):.4f}  "
                f"acc={val_metrics.get('accuracy', float('nan')):.4f}  freeze={freeze}"
            )

            val_loss = float(val_metrics.get("loss", float("inf")))
            ckpt = {
                "model": model.state_dict(),
                "epoch": ep + 1,
                "val": val_metrics,
                "cfg": {
                    "arch": cfg["model"]["arch"],
                    "display_name": cfg["model"]["display_name"],
                },
            }
            torch.save(ckpt, self.recorder.checkpoints_dir / "last.pth")
            if val_loss <= best_val:
                best_val = val_loss
                best_metrics = dict(val_metrics)
                torch.save(ckpt, self.recorder.checkpoints_dir / "best.pth")

        summary = {
            "status": "finished",
            "best_val": best_metrics,
            "history_tail": {
                "stage1_loss": history["stage1_loss"][-3:],
                "stage2_val": history["stage2_val"][-3:],
            },
            "freeze_encoders": freeze,
            "pretraining": bool(train_cfg.get("pretraining", True)),
            "homogeneous": bool(getattr(model, "homogeneous", False)),
            "ems_epochs": len(history["ems"]),
        }
        (Path(self.recorder.run_dir) / "history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if history["ems"]:
            (Path(self.recorder.run_dir) / "ems_history.json").write_text(
                json.dumps(history["ems"], indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        self.recorder.update_summary(**summary)
        print(f"[done] run_dir={self.recorder.run_dir}")
        return summary

    @torch.no_grad()
    def _evaluate(
        self,
        model: nn.Module,
        loader,
        criterion: nn.Module,
        *,
        limit: int = 0,
    ) -> dict[str, float]:
        model.eval()
        all_logits = []
        all_y = []
        for bi, batch in enumerate(loader):
            if limit and bi >= limit:
                break
            batch = _move_batch(batch, self.device)
            logits = model(
                batch["X"],
                batch["adj_list"],
                batch["edge_weight_list"],
                batch["mask_left"],
                batch["mask_right"],
            )
            all_logits.append(logits)
            all_y.append(batch["y"])
        if not all_logits:
            return {k: float("nan") for k in ("loss", "accuracy", "f1", "sensitivity", "auc")}
        logits = torch.cat(all_logits, dim=0)
        y = torch.cat(all_y, dim=0)
        return compute_classification_metrics(logits, y, criterion=criterion)
