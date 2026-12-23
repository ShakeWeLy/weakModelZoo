"""YOLOv5 训练器：训练 / 每 epoch 验证（mAP）/ EMA / checkpoint / 早停。

训练指标写入 TensorBoard（``runs/<name>/tensorboard/``）；控制台与 ``train.log`` 只保留每 epoch 摘要。
"""

from __future__ import annotations

import math
import random
import time
from itertools import islice
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import yaml

from src.models.detection.YOLO.distill import DetectionDistillLoss

from .config import ROOT
from .criterion import build_criterion
from .data import YoloDetDataset, collate_fn, load_dataset_meta
from .ema import ModelEMA
from .evaluator import evaluate
from .models import build_model, count_parameters
from .optim import build_optimizer, build_scheduler, step_scheduler
from .recorder import RunRecorder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str | None) -> torch.device:
    if requested and requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"[warn] 请求 {requested} 但 CUDA 不可用，改用 cpu")
        return torch.device("cpu")
    return torch.device(requested or ("cuda" if torch.cuda.is_available() else "cpu"))


def _on_off(flag: bool) -> str:
    return "on" if flag else "off"


def apply_set_hbs_batch(
    imgs: torch.Tensor,
    targets: torch.Tensor,
    *,
    prob: float = 0.5,
    rhos: Sequence[float] = (0.18, 0.28, 0.40),
    beta_min: float = 0.25,
    beta_max: float = 0.70,
    min_pad_px: float = 16.0,
    pad_scale: float = 1.5,
    feather_k: int = 15,
) -> torch.Tensor:
    """SET-HBS (adapted from Sun et al., CVPR 2025): training-stage 2D-FFT background high-frequency smoothing.

    Applies hierarchical Gaussian low-pass filtering in the 2D Fourier domain strictly to background regions
    outside generously padded, softly feathered ground-truth neighborhoods. Zero inference/ONNX/TRT cost.
    """
    if prob <= 0.0 or imgs.ndim != 4:
        return imgs
    b, _c, h, w = imgs.shape
    device = imgs.device
    orig_dtype = imgs.dtype
    apply_mask = torch.rand(b, device=device) < float(prob)
    if not apply_mask.any():
        return imgs
    sel_idx = apply_mask.nonzero(as_tuple=False).squeeze(1)
    n_sel = int(sel_idx.numel())
    sel_imgs = imgs[sel_idx].float()

    # Build smooth 2D Gaussian low-pass filter per selected image (no ringing artifacts)
    fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32) * 2.0
    fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32) * 2.0
    r2 = fy.view(-1, 1).square() + fx.view(1, -1).square()  # (H, W//2+1) in [0, 2]
    rho_choices = torch.tensor(tuple(float(r) for r in rhos), device=device, dtype=torch.float32)
    pick = torch.randint(0, len(rho_choices), (n_sel,), device=device)
    rho = rho_choices[pick].view(n_sel, 1, 1, 1)
    filt = torch.exp(-r2.view(1, 1, h, fx.numel()) / (2.0 * rho.square().clamp(min=1e-6)))
    img_low = torch.fft.irfft2(torch.fft.rfft2(sel_imgs) * filt, s=(h, w)).clamp(0.0, 1.0)

    # Generous soft-feathered foreground protection mask (prevents tight box-seam shortcuts)
    fg_mask = torch.zeros((n_sel, 1, h, w), device=device, dtype=torch.float32)
    if targets.numel() > 0:
        idx_map = {int(bi): li for li, bi in enumerate(sel_idx.tolist())}
        t_cpu = targets.detach().cpu()
        for row in t_cpu:
            bi = int(row[0].item())
            li = idx_map.get(bi)
            if li is None:
                continue
            xc, yc, bw, bh = float(row[2]) * w, float(row[3]) * h, float(row[4]) * w, float(row[5]) * h
            pad = max(float(min_pad_px), float(pad_scale) * max(bw, bh))
            x1 = max(0, int(math.floor(xc - 0.5 * bw - pad)))
            y1 = max(0, int(math.floor(yc - 0.5 * bh - pad)))
            x2 = min(w, int(math.ceil(xc + 0.5 * bw + pad)))
            y2 = min(h, int(math.ceil(yc + 0.5 * bh + pad)))
            if x2 > x1 and y2 > y1:
                fg_mask[li, 0, y1:y2, x1:x2] = 1.0
        fk = max(3, int(feather_k) | 1)
        fp = fk // 2
        fg_mask = F.avg_pool2d(fg_mask, kernel_size=fk, stride=1, padding=fp, count_include_pad=False)
        fg_mask = F.avg_pool2d(fg_mask, kernel_size=fk, stride=1, padding=fp, count_include_pad=False).clamp(0.0, 1.0)

    beta = (float(beta_min) + (float(beta_max) - float(beta_min)) * torch.rand(n_sel, 1, 1, 1, device=device))
    w_bg = beta * (1.0 - fg_mask)
    blended = sel_imgs * (1.0 - w_bg) + img_low * w_bg
    out = imgs.clone()
    out[sel_idx] = blended.to(dtype=orig_dtype)
    return out


class Trainer:
    def __init__(self, cfg: Mapping[str, Any], recorder: RunRecorder, device: torch.device) -> None:
        self.cfg = cfg
        self.recorder = recorder
        self.device = device
        self.log = recorder.logger()

        ds, hp, tr, loss_cfg, test_cfg = (
            cfg["dataset"], cfg["hyperparameters"], cfg["train"], cfg["loss"], cfg["test"],
        )
        self.hp, self.train_cfg = hp, tr
        self.num_epochs = int(hp["num_epochs"])
        self.img_size = int(ds["image_size"])
        self.limit_batches = int(tr.get("limit_batches", 0))
        self.train_fraction = float(tr.get("train_fraction", 1.0))
        if not (0.0 < self.train_fraction <= 1.0):
            raise ValueError(f"train.train_fraction 须在 (0, 1] 范围内，当前 {self.train_fraction}")
        self.grad_clip = float(tr.get("grad_clip_norm", 0.0))
        if self.grad_clip < 0:
            raise ValueError(f"train.grad_clip_norm 不能为负数，当前 {self.grad_clip}")
        self.use_amp = bool(tr.get("amp", False)) and device.type == "cuda"
        self.conf_thres = float(test_cfg.get("conf_thres", 0.001))
        self.iou_thres = float(test_cfg.get("iou_thres", 0.6))
        self.max_det = int(test_cfg.get("max_det", 300))

        set_seed(int(tr.get("seed", 42)))
        data_dir = self._resolve_data_dir(ds["data_dir"])
        self.nc, self.names = load_dataset_meta(data_dir)

        augment = bool(ds.get("augment", False))
        mosaic_prob = float(ds.get("mosaic_prob", 0.0)) if augment else 0.0
        fliplr = float(ds.get("fliplr", 0.0)) if augment else 0.0
        hsv_h = float(ds.get("hsv_h", 0.0)) if augment else 0.0
        hsv_s = float(ds.get("hsv_s", 0.0)) if augment else 0.0
        hsv_v = float(ds.get("hsv_v", 0.0)) if augment else 0.0
        motion_blur_prob = float(ds.get("motion_blur_prob", 0.0)) if augment else 0.0
        motion_blur_max_k = int(ds.get("motion_blur_max_k", 5))
        self.close_mosaic = int(ds.get("close_mosaic", 0))
        if self.close_mosaic < 0:
            raise ValueError(f"dataset.close_mosaic 不能为负数，当前 {self.close_mosaic}")
        self.close_mosaic_epoch = (
            self.num_epochs - self.close_mosaic + 1
            if (mosaic_prob > 0 and 0 < self.close_mosaic < self.num_epochs)
            else None
        )
        self._mosaic_closed = False

        # SET-HBS (CVPR 2025 adapted): training-stage 2D-FFT high-frequency background smoothing (0 inference cost)
        self.set_hbs_prob = float(tr.get("set_hbs_prob", 0.0))
        if not (0.0 <= self.set_hbs_prob <= 1.0):
            raise ValueError(f"train.set_hbs_prob 须在 [0, 1] 范围内，当前 {self.set_hbs_prob}")
        hbs_rhos_raw = tr.get("set_hbs_rhos", (0.18, 0.28, 0.40))
        self.set_hbs_rhos = tuple(float(r) for r in hbs_rhos_raw)
        self.set_hbs_beta_min = float(tr.get("set_hbs_beta_min", 0.25))
        self.set_hbs_beta_max = float(tr.get("set_hbs_beta_max", 0.70))
        self.set_hbs_close_epochs = int(tr.get("set_hbs_close_epochs", self.close_mosaic))
        self.set_hbs_stop_epoch = (
            self.num_epochs - self.set_hbs_close_epochs + 1
            if (self.set_hbs_prob > 0.0 and 0 < self.set_hbs_close_epochs < self.num_epochs)
            else None
        )

        self.train_set = YoloDetDataset(
            data_dir / "images" / "train", data_dir / "labels" / "train", self.img_size,
            train=True, mosaic_prob=mosaic_prob, fliplr=fliplr,
            hsv_h=hsv_h, hsv_s=hsv_s, hsv_v=hsv_v,
            motion_blur_prob=motion_blur_prob, motion_blur_max_k=motion_blur_max_k,
        )
        self.val_set = YoloDetDataset(
            data_dir / "images" / "val", data_dir / "labels" / "val", self.img_size, train=False,
        )
        self._batch_size = int(ds["batch_size"])
        self._num_workers = int(ds.get("num_workers", 0))
        self._pin_memory = device.type == "cuda"
        self.train_loader = self._build_train_loader()
        self.val_loader = DataLoader(self.val_set, batch_size=self._batch_size, shuffle=False,
                                     num_workers=self._num_workers, collate_fn=collate_fn,
                                     pin_memory=self._pin_memory)

        self.model = build_model(cfg, self.nc).to(device)
        init_ckpt = tr.get("init_checkpoint")
        if init_ckpt:
            init_path = Path(str(init_ckpt)).expanduser()
            if not init_path.is_absolute():
                init_path = (ROOT / init_path).resolve()
            if not init_path.is_file():
                raise FileNotFoundError(f"未找到 train.init_checkpoint: {init_path}")
            init_data = torch.load(init_path, map_location=device, weights_only=False)
            self.model.load_state_dict(init_data["model"])
            self.log.info(f"[init] 已从 {init_path} 加载初始化权重（用于剪枝/微调恢复）")
        self.criterion = build_criterion(cfg, self.model, self.img_size).to(device)
        self.loss_names = tuple(getattr(self.criterion, "item_names", ("box", "obj", "cls")))

        self.teacher_model: nn.Module | None = None
        self.kd_criterion: DetectionDistillLoss | None = None
        kd_cfg = cfg.get("distill") or {}
        if bool(kd_cfg.get("enabled", False)):
            t_dir = Path(str(kd_cfg["teacher_run_dir"])).expanduser()
            if not t_dir.is_absolute():
                t_dir = (ROOT / t_dir).resolve()
            t_cfg_path = t_dir / "config.yaml"
            t_ckpt_name = str(kd_cfg.get("teacher_checkpoint", "best"))
            t_ckpt_path = t_dir / "checkpoints" / f"{t_ckpt_name}.pth"
            if not t_cfg_path.is_file() or not t_ckpt_path.is_file():
                raise FileNotFoundError(f"蒸馏 Teacher 不完整: config={t_cfg_path}, ckpt={t_ckpt_path}")
            t_cfg = yaml.safe_load(t_cfg_path.read_text(encoding="utf-8"))
            self.teacher_model = build_model(t_cfg, self.nc).to(device)
            t_state = torch.load(t_ckpt_path, map_location=device, weights_only=False)
            self.teacher_model.load_state_dict(t_state["model"])
            self.teacher_model.eval()
            for p in self.teacher_model.parameters():
                p.requires_grad_(False)
            s_ch = tuple(int(c) for c in self.model.neck.out_channels)
            t_ch = tuple(int(c) for c in self.teacher_model.neck.out_channels)
            self.kd_criterion = DetectionDistillLoss(
                student_channels=s_ch,
                teacher_channels=t_ch,
                strides=self.model.detect.stride,
                nc=self.nc,
                reg_max=int(self.model.detect.reg_max),
                feat_mode=str(kd_cfg.get("feat_mode", "cwd")),
                feat_gain=float(kd_cfg.get("feat_gain", 1.0)),
                dfl_gain=float(kd_cfg.get("dfl_gain", 1.5)),
                cls_gain=float(kd_cfg.get("cls_gain", 1.0)),
                temp_feat=float(kd_cfg.get("temp_feat", 4.0)),
                temp_dfl=float(kd_cfg.get("temp_dfl", 2.0)),
                temp_cls=float(kd_cfg.get("temp_cls", 2.0)),
                fg_mask_weight=float(kd_cfg.get("fg_mask_weight", 4.0)),
                bg_mask_weight=float(kd_cfg.get("bg_mask_weight", 0.25)),
                fg_cls_weight=float(kd_cfg.get("fg_cls_weight", 4.0)),
                hard_bg_cls_weight=float(kd_cfg.get("hard_bg_cls_weight", 2.0)),
                hard_bg_thres=float(kd_cfg.get("hard_bg_thres", 0.05)),
            ).to(device)
            self.loss_names = (*self.loss_names, *self.kd_criterion.item_names)
            self.log.info(
                f"[KD] Teacher={t_dir.name} ({count_parameters(self.teacher_model) / 1e6:.2f}M) -> "
                f"Student={count_parameters(self.model) / 1e6:.2f}M"
            )

        self.optimizer = build_optimizer(hp, self.model)
        if self.kd_criterion is not None:
            kd_params = [p for p in self.kd_criterion.parameters() if p.requires_grad]
            if kd_params:
                self.optimizer.param_groups[1]["params"].extend(kd_params)
        self.scheduler = build_scheduler(hp, self.optimizer, self.num_epochs)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.val_interval = int(tr.get("val_interval", 1))
        self.val_last_epochs = int(tr.get("val_last_epochs", 0))
        if self.val_interval < 0 or self.val_last_epochs < 0:
            raise ValueError(
                f"train.val_interval/val_last_epochs 不能为负数，当前 {self.val_interval}/{self.val_last_epochs}"
            )

        self.full_nb = len(self.train_loader)
        if self.limit_batches > 0:
            self.epoch_batches = min(self.limit_batches, self.full_nb)
        elif self.train_fraction < 1.0:
            self.epoch_batches = max(1, math.ceil(self.full_nb * self.train_fraction))
        else:
            self.epoch_batches = 0
        self.nb = self.epoch_batches if self.epoch_batches else self.full_nb

        # 保持 ema_tau 按总优化步数（默认 2000）计算：若随 batch 抽样缩小 tau 而 decay 仍为 0.9999，
        # 会使 d 在 E40 左右提前饱和到 0.9999（每轮仅更新 0.88%），导致 EMA 权重冻结在中期水平。
        self.ema_tau = float(tr.get("ema_tau", 2000))
        self.use_ema = bool(tr.get("ema", False))
        self.ema = ModelEMA(self.model, float(tr.get("ema_decay", 0.9999)), self.ema_tau) \
            if self.use_ema else None
        self.eval_model = self.ema.ema if self.ema is not None else self.model

        # 官方风格的 warmup：按全量 batch 数保底热身步数，避免 --fast 抽样把 warmup 缩水导致早期炸梯度
        self.warmup_epochs = float(hp.get("warmup_epochs", 0.0))
        self.warmup_bias_lr = float(hp.get("warmup_bias_lr", 0.1))
        self.warmup_momentum = float(hp.get("warmup_momentum", 0.8))
        self.momentum = float(hp.get("momentum", 0.937))
        if self.warmup_epochs > 0:
            total_steps = self.nb * self.num_epochs
            full_nw = max(round(self.warmup_epochs * self.full_nb), 100)
            fast_nw = round(self.warmup_epochs * self.nb)
            self.nw = max(fast_nw, min(full_nw, total_steps // 3)) if self.epoch_batches else full_nw
        else:
            self.nw = 0

        self.early_stopping = bool(tr.get("early_stopping", False))
        self.patience = int(tr.get("early_stopping_patience", 0))
        self.min_delta = float(tr.get("early_stopping_min_delta", 0.0))
        if self.early_stopping and self.patience <= 0:
            raise ValueError("early_stopping=true 时需要 early_stopping_patience > 0")

        self.writer = recorder.tensorboard_writer()

    @staticmethod
    def _resolve_data_dir(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (ROOT / path).resolve()

    def _build_train_loader(self) -> DataLoader:
        return DataLoader(
            self.train_set,
            batch_size=self._batch_size,
            shuffle=True,
            num_workers=self._num_workers,
            collate_fn=collate_fn,
            pin_memory=self._pin_memory,
        )

    def _maybe_close_mosaic(self, epoch: int) -> None:
        if self._mosaic_closed or self.close_mosaic_epoch is None or epoch < self.close_mosaic_epoch:
            return
        self.train_set.mosaic_prob = 0.0
        self.train_loader = self._build_train_loader()
        self._mosaic_closed = True
        self.log.info(
            f"[E{epoch:03d}/{self.num_epochs}] 关闭 Mosaic 数据增强，最后 {self.close_mosaic} 个 epoch 使用原图微调"
        )

    def _should_eval(self, epoch: int) -> bool:
        if epoch == self.num_epochs:
            return True
        if self.val_last_epochs > 0 and epoch > self.num_epochs - self.val_last_epochs:
            return True
        if self.val_interval > 0 and epoch % self.val_interval == 0:
            return True
        return False

    def _batches(self, loader: DataLoader):
        return islice(loader, self.epoch_batches) if self.epoch_batches else loader

    def _log_setup(self) -> None:
        cfg, log = self.cfg, self.log
        model_cfg, ds = cfg["model"], cfg["dataset"]
        augment = bool(ds.get("augment", False))
        mosaic_desc = f"mosaic_prob={ds.get('mosaic_prob')}"
        if augment and self.close_mosaic > 0 and float(ds.get("mosaic_prob", 0.0)) > 0:
            if self.close_mosaic_epoch is not None:
                mosaic_desc += f", close_mosaic={self.close_mosaic}@E{self.close_mosaic_epoch}"
            else:
                mosaic_desc += f", close_mosaic={self.close_mosaic}(总轮数不足保持开启)"
        clip_desc = f"({self.grad_clip:g})" if self.grad_clip > 0 else ""
        ema_desc = f"(tau={self.ema_tau:g})" if self.use_ema else ""
        if self.val_interval == 1:
            val_desc = "每轮"
        elif self.val_interval == 0:
            val_desc = f"末{max(self.val_last_epochs, 1)}轮"
        else:
            val_desc = f"每{self.val_interval}轮" + (f"+末{self.val_last_epochs}轮" if self.val_last_epochs > 0 else "")
        log.info(f"实验 {self.recorder.name} | 模型 {model_cfg['display_name']} ({model_cfg['arch']}"
                 f"-{model_cfg.get('params', {}).get('variant', '')}) | 设备 {self.device}")
        log.info(f"数据 train={len(self.train_set)} / val={len(self.val_set)} 图片 | "
                 f"image_size={self.img_size} batch_size={ds['batch_size']} | 类别 nc={self.nc} {self.names}")
        log.info(f"参数量 {count_parameters(self.model) / 1e6:.2f}M")
        if hasattr(self.criterion, "describe"):
            log.info(self.criterion.describe())
        if self.kd_criterion is not None:
            log.info(self.kd_criterion.describe())
        if self.set_hbs_prob > 0.0:
            stop_txt = f"@E{self.set_hbs_stop_epoch}" if self.set_hbs_stop_epoch is not None else "全程开启"
            log.info(
                f"[SET-HBS] prob={self.set_hbs_prob:g} rhos={self.set_hbs_rhos} "
                f"beta=[{self.set_hbs_beta_min:g},{self.set_hbs_beta_max:g}] close={stop_txt} (零推理开销)"
            )
        log.info(f"优化器 {self.hp.get('optimizer')} lr={self.hp['learning_rate']} "
                 f"momentum={self.hp.get('momentum')} wd={self.hp.get('weight_decay')} | "
                 f"调度 {self.hp.get('lr_scheduler')} | epochs={self.num_epochs} | warmup={self.nw}steps")
        aug_extras = ""
        if augment:
            hsv_vals = (float(ds.get("hsv_h", 0.0)), float(ds.get("hsv_s", 0.0)), float(ds.get("hsv_v", 0.0)))
            if any(v > 0 for v in hsv_vals):
                aug_extras += f", hsv=({hsv_vals[0]:g},{hsv_vals[1]:g},{hsv_vals[2]:g})"
            mb_p = float(ds.get("motion_blur_prob", 0.0))
            if mb_p > 0:
                aug_extras += f", motion_blur={mb_p:g}(k<={int(ds.get('motion_blur_max_k', 5))})"
        log.info(f"开关 | AMP={_on_off(self.use_amp)} | EMA={_on_off(self.use_ema)}{ema_desc} | "
                 f"数据增强={_on_off(augment)} "
                 f"({mosaic_desc}, fliplr={ds.get('fliplr')}{aug_extras}) | "
                 f"梯度裁剪={_on_off(self.grad_clip > 0)}{clip_desc} | "
                 f"验证={val_desc} | "
                 f"早停={_on_off(self.early_stopping)}"
                 + (f"(patience={self.patience})" if self.early_stopping else ""))
        if self.epoch_batches:
            mode_tag = "quick" if self.cfg.get("_meta", {}).get("quick") else "fast"
            pct = 100.0 * self.epoch_batches / max(self.full_nb, 1)
            log.info(
                f"[{mode_tag}] 每个 epoch 从全量洗牌训练集抽取 {self.epoch_batches}/{self.full_nb} 个 batch "
                f"(~{pct:.1f}%), val 保持全量 {len(self.val_set)} 张"
            )

    def _warmup(self, ni: int, epoch_lrs: list[float]) -> None:
        """迭代级 warmup：ni 为全局迭代步，超过 nw 后不再干预（交给 epoch 级调度器）。"""
        if ni > self.nw:
            return
        for j, g in enumerate(self.optimizer.param_groups):
            start = self.warmup_bias_lr if j == 2 else 0.0  # 参数分组顺序：[BN, 卷积权重, bias]
            g["lr"] = float(np.interp(ni, [0, self.nw], [start, epoch_lrs[j]]))
            if "momentum" in g:
                g["momentum"] = float(np.interp(ni, [0, self.nw], [self.warmup_momentum, self.momentum]))

    def _train_epoch(self, epoch: int) -> list[float]:
        self.model.train()
        n_items = len(self.loss_names)
        sums = torch.zeros(n_items)
        n = 0
        epoch_lrs = [g["lr"] for g in self.optimizer.param_groups]
        for i, (imgs, targets) in enumerate(self._batches(self.train_loader)):
            imgs = imgs.to(self.device, non_blocking=True).float() / 255.0
            targets = targets.to(self.device, non_blocking=True)
            if self.set_hbs_prob > 0.0 and (self.set_hbs_stop_epoch is None or epoch < self.set_hbs_stop_epoch):
                imgs = apply_set_hbs_batch(
                    imgs,
                    targets,
                    prob=self.set_hbs_prob,
                    rhos=self.set_hbs_rhos,
                    beta_min=self.set_hbs_beta_min,
                    beta_max=self.set_hbs_beta_max,
                )
            self._warmup((epoch - 1) * self.nb + i, epoch_lrs)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(self.device.type, enabled=self.use_amp):
                preds = self.model(imgs)
            # YOLOv5: list[Tensor]；YOLOv8: dict
            if isinstance(preds, (list, tuple)):
                loss, items = self.criterion([p.float() for p in preds], targets)
            else:
                loss, items = self.criterion(preds, targets)
            if self.teacher_model is not None and self.kd_criterion is not None and isinstance(preds, Mapping):
                with torch.inference_mode():
                    t_out = self.teacher_model(imgs)
                t_preds = t_out[1] if isinstance(t_out, tuple) else t_out
                kd_loss, kd_items = self.kd_criterion(preds, t_preds, targets)
                # YOLOv8Loss 返回 loss.sum() * batch_size，KD 同尺度乘以 batch_size 保持梯度比例一致
                loss = loss + kd_loss * imgs.shape[0]
                items = torch.cat([items, kd_items], dim=0)
            self.scaler.scale(loss).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.ema is not None:
                self.ema.update(self.model)
            sums += items.detach().float().cpu()
            n += 1
        return (sums / max(n, 1)).tolist()

    def _log_train_epoch(self, epoch: int, lr: float, item_vals: Sequence[float], seconds: float) -> None:
        loss_txt = " ".join(f"{name} {val:.4f}" for name, val in zip(self.loss_names, item_vals))
        self.log.info(
            f"[E{epoch:03d}/{self.num_epochs}] train | loss {loss_txt} | lr {lr:.2e} | {seconds:.1f}s"
        )

    def _log_val_epoch(self, m: Mapping[str, Any], val_seconds: float) -> None:
        self.log.info(
            f"  [val] loss {m['val_loss']:.4f} | "
            f"mAP50 {m['map50']:.4f} mAP50-95 {m['map']:.4f} P {m['precision']:.4f} R {m['recall']:.4f} | "
            f"{val_seconds:.1f}s"
        )

    def _write_epoch_scalars(self, m: Mapping[str, Any], per_class: Mapping[str, float]) -> None:
        epoch, w = m["epoch"], self.writer
        for name in self.loss_names:
            w.add_scalar(f"loss/{name}", m[name], epoch)
        if m.get("val_loss") is not None:
            w.add_scalar("loss/val", m["val_loss"], epoch)
            w.add_scalar("metrics/precision", m["precision"], epoch)
            w.add_scalar("metrics/recall", m["recall"], epoch)
            w.add_scalar("metrics/mAP50", m["map50"], epoch)
            w.add_scalar("metrics/mAP50-95", m["map"], epoch)
        w.add_scalar("lr", m["lr"], epoch)
        w.add_scalar("time/epoch_seconds", m["seconds"], epoch)
        for name, ap in per_class.items():
            w.add_scalar(f"class_ap50/{name}", ap, epoch)

    def _write_config_text(self) -> None:
        text = self.recorder.config_path.read_text(encoding="utf-8")
        self.writer.add_text("config", f"```yaml\n{text}\n```", 0)

    def _state(self, epoch: int, val: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "model": self.eval_model.state_dict(),
            "epoch": epoch,
            "nc": self.nc,
            "names": self.names,
            "img_size": self.img_size,
            "metrics": {k: val[k] for k in ("map50", "map", "precision", "recall") if k in val},
        }

    def fit(self) -> dict[str, Any]:
        self._log_setup()
        self._write_config_text()
        best, best_loss, best_epoch, last_map_improved_epoch, stale, completed = -1.0, float("inf"), None, 0, 0, 0
        status = "completed"
        best_metrics: dict[str, Any] | None = None
        last: dict[str, Any] = {}
        try:
            for epoch in range(1, self.num_epochs + 1):
                self._maybe_close_mosaic(epoch)
                start = time.time()
                lr = self.optimizer.param_groups[0]["lr"]
                item_vals = self._train_epoch(epoch)
                train_seconds = round(time.time() - start, 2)
                self._log_train_epoch(epoch, lr, item_vals, train_seconds)

                do_val = self._should_eval(epoch)
                val_seconds = 0.0
                if do_val:
                    val_start = time.time()
                    val = evaluate(
                        self.eval_model, self.val_loader, self.device, img_size=self.img_size, names=self.names,
                        criterion=self.criterion, conf_thres=self.conf_thres, iou_thres=self.iou_thres,
                        max_det=self.max_det, use_amp=self.use_amp,
                    )
                    val_seconds = round(time.time() - val_start, 2)
                else:
                    val = {}

                completed = epoch
                last = {
                    "epoch": epoch,
                    "lr": lr,
                    **dict(zip(self.loss_names, item_vals)),
                    "train_seconds": train_seconds,
                    **(
                        {
                            "val_loss": val.get("val_loss", 0.0),
                            "map50": val["map50"],
                            "map": val["map"],
                            "precision": val["precision"],
                            "recall": val["recall"],
                            "val_seconds": val_seconds,
                        }
                        if do_val
                        else {}
                    ),
                    "seconds": round(time.time() - start, 2),
                }
                if do_val:
                    self._log_val_epoch(last, val_seconds)
                self._write_epoch_scalars(last, val.get("per_class_ap50", {}))

                state = self._state(epoch, val)
                self.recorder.save_checkpoint("last", state)
                if do_val:
                    # best 依据 mAP50-95；mAP 相同（如早期全为 0）时以验证损失更低者为准
                    map_improved = val["map"] > best + self.min_delta
                    loss_better = val["map"] >= best and val["val_loss"] < best_loss
                    if map_improved:
                        last_map_improved_epoch = epoch
                    if map_improved or loss_better:
                        best, best_loss, best_epoch = val["map"], val["val_loss"], epoch
                        best_metrics = dict(last)
                        self.recorder.save_checkpoint("best", state)
                        self.log.info(f"  * best mAP50-95={val['map']:.4f} val={val['val_loss']:.4f} "
                                      f"-> checkpoints/best.pth")
                    stale = epoch - last_map_improved_epoch
                step_scheduler(self.scheduler)
                self.writer.flush()

                if do_val and self.early_stopping and stale >= self.patience:
                    status = "early_stopped"
                    self.log.info(f"早停: mAP50-95 连续 {stale} epoch 未提升（patience={self.patience}），"
                                  f"在 epoch {epoch} 停止")
                    break
        except KeyboardInterrupt:
            status = "interrupted"
            self.log.info("训练被手动中断，已保存的 checkpoint 仍可用于 eval")
        except Exception:
            status = "failed"
            raise
        finally:
            self.writer.close()
            self.recorder.finish_training(
                status=status,
                best_map50_95=best if best_epoch is not None else None,
                best_epoch=best_epoch,
                completed_epochs=completed,
                best_metrics=best_metrics,
                last_metrics=last or None,
            )
            self.log.info(f"结束 status={status} | best mAP50-95={max(best, 0.0):.4f} @ epoch {best_epoch} | "
                          f"TensorBoard: {self.recorder.tensorboard_dir}")
        return {"status": status, "best_map50_95": best, "best_epoch": best_epoch}
