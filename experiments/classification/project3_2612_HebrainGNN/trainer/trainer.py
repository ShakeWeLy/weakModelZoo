"""两阶段训练器：支持 full / scratch / ssl（Table2 & Fig.6）。

mode:
  - full    : Stage1 对比预训练 + Stage2 微调（HebrainGNN）
  - scratch : 不预训练，直接监督（HebrainGNN-Scratch）
  - ssl     : 只预训练，表征接逻辑回归（HebrainGNN-SSL）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn

from .config import ROOT
from .data import build_datamodule, sync_andi41_dataset_dims
from .metrics import compute_classification_metrics
from .models import build_model
from .optim import build_optimizer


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


def _record_ems(model, loader, device, *, limit: int, stage: str, epoch: int) -> dict:
    from src.models.graph.HebrainGNN.ems import evaluate_ems_loader  # noqa: WPS433

    stats = evaluate_ems_loader(
        model, loader, device, limit_batches=limit, move_batch=_move_batch
    )
    return {"stage": stage, "epoch": epoch, "layers": stats["layers"]}


def resolve_train_mode(train_cfg: Mapping[str, Any]) -> str:
    """归一化 mode；兼容旧开关 pretraining / freeze_encoders。"""
    mode = str(train_cfg.get("mode", "") or "").strip().lower()
    if mode in {"full", "scratch", "ssl"}:
        return mode
    # 旧配置回退
    if not bool(train_cfg.get("pretraining", True)):
        return "scratch"
    if bool(train_cfg.get("ssl_linear", False)):
        return "ssl"
    return "full"


def _selection_score(metrics: Mapping[str, float]) -> float:
    """选 checkpoint：优先 F1，其次 AUC，再用 -loss。"""
    f1 = float(metrics.get("f1", float("nan")))
    auc = float(metrics.get("auc", float("nan")))
    loss = float(metrics.get("loss", float("nan")))
    if f1 == f1:  # not NaN
        return f1 + (0.01 * auc if auc == auc else 0.0)
    if auc == auc:
        return auc
    if loss == loss:
        return -loss
    return float("-inf")


class TwoStageTrainer:
    """HebrainGNN 训练器（full / scratch / ssl）。"""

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
        mode = resolve_train_mode(train_cfg)
        seed = int(train_cfg.get("seed", 0))
        torch.manual_seed(seed)

        ds_name = str(cfg.get("dataset", {}).get("dataset_name", "")).lower()
        if ds_name in {"andi41", "andi41_dfsc", "real_andi41"}:
            npz_path = sync_andi41_dataset_dims(cfg)
            print(
                f"[data] andi41 npz={npz_path} "
                f"N={cfg['dataset']['num_nodes']} C0={cfg['dataset']['in_channels']} "
                f"classes={cfg['dataset']['num_classes']}"
            )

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

        history: dict[str, Any] = {
            "mode": mode,
            "stage1_loss": [],
            "stage2_train": [],
            "stage2_val": [],
            "ems": [],
        }
        limit = int(train_cfg.get("limit_batches", 0) or 0)
        track_ems = bool(train_cfg.get("track_ems", False)) and mode != "ssl"
        ems_epoch_global = 0
        best_metrics: dict[str, float] = {}

        do_pretrain = mode in {"full", "ssl"}
        if do_pretrain:
            ems_epoch_global = self._run_pretrain(
                model, mi_loss, train_loader, history, limit, track_ems, ems_epoch_global
            )

        if mode == "ssl":
            best_metrics = self._run_ssl_linear(
                model, train_loader, val_loader, history, limit, cfg
            )
        else:
            freeze = bool(train_cfg.get("freeze_encoders", False)) if mode == "full" else False
            best_metrics = self._run_supervised(
                model,
                train_loader,
                val_loader,
                ce,
                history,
                limit,
                track_ems,
                ems_epoch_global,
                freeze=freeze,
            )

        summary = {
            "status": "finished",
            "mode": mode,
            "train_ratio": float(cfg.get("dataset", {}).get("train_ratio", 1.0)),
            "best_val": best_metrics,
            "history_tail": {
                "stage1_loss": history["stage1_loss"][-3:],
                "stage2_val": history["stage2_val"][-3:],
            },
            "homogeneous": bool(getattr(model, "homogeneous", False)),
            "ems_epochs": len(history["ems"]),
        }
        (Path(self.recorder.run_dir) / "history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        if history["ems"]:
            (Path(self.recorder.run_dir) / "ems_history.json").write_text(
                json.dumps(history["ems"], indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        # Fig.6 / Table2 用的精简指标
        metrics_path = Path(self.recorder.run_dir) / "metrics.json"
        metrics_path.write_text(
            json.dumps(
                {
                    "mode": mode,
                    "train_ratio": summary["train_ratio"],
                    "val": best_metrics,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        self.recorder.update_summary(**summary)
        print(
            f"[done] mode={mode} train_ratio={summary['train_ratio']:.2f} "
            f"val_f1={best_metrics.get('f1', float('nan')):.4f} "
            f"val_auc={best_metrics.get('auc', float('nan')):.4f} "
            f"run_dir={self.recorder.run_dir}"
        )
        return summary

    def _run_pretrain(
        self,
        model,
        mi_loss,
        train_loader,
        history,
        limit,
        track_ems,
        ems_epoch_global,
    ) -> int:
        cfg = self.cfg
        train_cfg = cfg["train"]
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
                    model,
                    train_loader,
                    self.device,
                    limit=limit,
                    stage="stage1",
                    epoch=ems_epoch_global,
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
        return ems_epoch_global

    def _run_supervised(
        self,
        model,
        train_loader,
        val_loader,
        ce,
        history,
        limit,
        track_ems,
        ems_epoch_global,
        *,
        freeze: bool,
    ) -> dict[str, float]:
        cfg = self.cfg
        train_cfg = cfg["train"]
        model.set_encoder_trainable(not freeze)
        if freeze:
            opt2 = build_optimizer(
                list(model.readout.parameters()) + list(model.classifier.parameters()),
                cfg,
            )
        else:
            opt2 = build_optimizer(model, cfg)

        stage2_epochs = int(cfg["hyperparameters"].get("num_epochs", 1))
        best_score = float("-inf")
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
                    nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], clip
                    )
                opt2.step()
                train_losses.append(float(loss.item()))

            train_loss = sum(train_losses) / max(len(train_losses), 1)
            val_metrics = self._evaluate(model, val_loader, ce, limit=limit)
            history["stage2_train"].append({"loss": train_loss})
            history["stage2_val"].append(val_metrics)
            ems_epoch_global += 1
            if track_ems:
                ems_rec = _record_ems(
                    model,
                    train_loader,
                    self.device,
                    limit=limit,
                    stage="stage2",
                    epoch=ems_epoch_global,
                )
                history["ems"].append(ems_rec)
            print(
                f"[Stage2] epoch {ep + 1}/{stage2_epochs}  "
                f"train_loss={train_loss:.4f}  val_loss={val_metrics.get('loss', float('nan')):.4f}  "
                f"f1={val_metrics.get('f1', float('nan')):.4f}  "
                f"auc={val_metrics.get('auc', float('nan')):.4f}  freeze={freeze}"
            )

            score = _selection_score(val_metrics)
            ckpt = {
                "model": model.state_dict(),
                "epoch": ep + 1,
                "val": val_metrics,
                "cfg": {
                    "arch": cfg["model"]["arch"],
                    "display_name": cfg["model"]["display_name"],
                    "mode": resolve_train_mode(train_cfg),
                },
            }
            torch.save(ckpt, self.recorder.checkpoints_dir / "last.pth")
            if score >= best_score:
                best_score = score
                best_metrics = dict(val_metrics)
                torch.save(ckpt, self.recorder.checkpoints_dir / "best.pth")
        return best_metrics

    def _run_ssl_linear(
        self,
        model,
        train_loader,
        val_loader,
        history,
        limit,
        cfg,
    ) -> dict[str, float]:
        """HebrainGNN-SSL：冻结编码器，mean(Z)‖mean(HΦ) 上训逻辑回归。"""
        model.set_encoder_trainable(False)
        model.eval()
        feat_dim = 2 * int(cfg["model"]["params"].get("hidden_dim", 64))
        num_classes = int(cfg["dataset"].get("num_classes", 2))
        linear = nn.Linear(feat_dim, num_classes).to(self.device)
        opt = build_optimizer(linear, cfg)
        ce = nn.CrossEntropyLoss()
        epochs = int(cfg["hyperparameters"].get("num_epochs", 1))
        best_score = float("-inf")
        best_metrics: dict[str, float] = {}

        for ep in range(epochs):
            linear.train()
            train_losses = []
            for bi, batch in enumerate(train_loader):
                if limit and bi >= limit:
                    break
                batch = _move_batch(batch, self.device)
                with torch.no_grad():
                    feat = model.extract_ssl_features(
                        batch["X"],
                        batch["adj_list"],
                        batch["edge_weight_list"],
                        batch["mask_left"],
                        batch["mask_right"],
                    )
                opt.zero_grad(set_to_none=True)
                logits = linear(feat)
                loss = ce(logits, batch["y"])
                loss.backward()
                opt.step()
                train_losses.append(float(loss.item()))

            train_loss = sum(train_losses) / max(len(train_losses), 1)
            val_metrics = self._evaluate_ssl(model, linear, val_loader, ce, limit=limit)
            history["stage2_train"].append({"loss": train_loss})
            history["stage2_val"].append(val_metrics)
            print(
                f"[SSL-Linear] epoch {ep + 1}/{epochs}  "
                f"train_loss={train_loss:.4f}  val_loss={val_metrics.get('loss', float('nan')):.4f}  "
                f"f1={val_metrics.get('f1', float('nan')):.4f}  "
                f"auc={val_metrics.get('auc', float('nan')):.4f}"
            )
            score = _selection_score(val_metrics)
            ckpt = {
                "model": model.state_dict(),
                "linear": linear.state_dict(),
                "epoch": ep + 1,
                "val": val_metrics,
                "mode": "ssl",
            }
            torch.save(ckpt, self.recorder.checkpoints_dir / "last.pth")
            if score >= best_score:
                best_score = score
                best_metrics = dict(val_metrics)
                torch.save(ckpt, self.recorder.checkpoints_dir / "best.pth")
        return best_metrics

    @torch.no_grad()
    def _evaluate(self, model, loader, criterion, *, limit: int = 0) -> dict[str, float]:
        model.eval()
        all_logits, all_y = [], []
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
        return compute_classification_metrics(
            torch.cat(all_logits, dim=0), torch.cat(all_y, dim=0), criterion=criterion
        )

    @torch.no_grad()
    def _evaluate_ssl(self, model, linear, loader, criterion, *, limit: int = 0) -> dict[str, float]:
        model.eval()
        linear.eval()
        all_logits, all_y = [], []
        for bi, batch in enumerate(loader):
            if limit and bi >= limit:
                break
            batch = _move_batch(batch, self.device)
            feat = model.extract_ssl_features(
                batch["X"],
                batch["adj_list"],
                batch["edge_weight_list"],
                batch["mask_left"],
                batch["mask_right"],
            )
            all_logits.append(linear(feat))
            all_y.append(batch["y"])
        if not all_logits:
            return {k: float("nan") for k in ("loss", "accuracy", "f1", "sensitivity", "auc")}
        return compute_classification_metrics(
            torch.cat(all_logits, dim=0), torch.cat(all_y, dim=0), criterion=criterion
        )
