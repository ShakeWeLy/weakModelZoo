"""YOLO 格式检测数据集。

- 训练：按 ``mosaic_prob`` 使用 Mosaic（复用 ``src/utils/data/yolo/mosaic.py``），否则 letterbox；
  再以 ``fliplr`` 概率水平翻转。
- 验证 / 测试：仅 letterbox，保证与推理时的几何变换一致。

返回：图像 uint8 (3, H, W) RGB，标签 float (n, 5) -> (cls, xc, yc, w, h)，均相对于 image_size 的正方形画布。
``collate_fn`` 会把标签拼接为 (nt, 6)，第一列为 batch 内图像索引。
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

from .config import ROOT

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.data.yolo.mosaic import IMG_EXTS, mosaic, read_yolo_labels  # noqa: E402


def load_dataset_meta(data_dir: Path) -> tuple[int, list[str]]:
    """读取 data_dir/data.yaml 中的类别信息，返回 (nc, names)。"""
    with (Path(data_dir) / "data.yaml").open(encoding="utf-8") as f:
        meta = yaml.safe_load(f)
    names = meta["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    names = [str(n) for n in names]
    nc = int(meta.get("nc", len(names)))
    if nc != len(names):
        raise ValueError(f"data.yaml 中 nc={nc} 与 names 数量 {len(names)} 不一致")
    return nc, names


def letterbox(img: np.ndarray, labels: np.ndarray, size: int, fill: int = 114) -> tuple[np.ndarray, np.ndarray]:
    """等比缩放并居中填充到 size x size；标签同步变换并归一化到画布尺寸。"""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    padw, padh = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), fill, dtype=np.uint8)
    interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
    canvas[padh:padh + nh, padw:padw + nw] = cv2.resize(img, (nw, nh), interpolation=interp)

    labels = labels.astype(np.float32, copy=True)
    if len(labels):
        labels[:, 1] = (labels[:, 1] * nw + padw) / size
        labels[:, 2] = (labels[:, 2] * nh + padh) / size
        labels[:, 3] = labels[:, 3] * nw / size
        labels[:, 4] = labels[:, 4] * nh / size
    return canvas, labels


def augment_hsv(img: np.ndarray, hgain: float = 0.0, sgain: float = 0.0, vgain: float = 0.0) -> np.ndarray:
    """Ultralytics 风格 HSV 光度抖动，覆盖低对比度/夜幕明暗变化。"""
    if hgain <= 0 and sgain <= 0 and vgain <= 0:
        return img
    r = np.random.uniform(-1, 1, 3) * np.array([hgain, sgain, vgain]) + 1.0
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    x = np.arange(0, 256, dtype=r.dtype)
    lut_hue = ((x * r[0]) % 180).astype(img.dtype)
    lut_sat = np.clip(x * r[1], 0, 255).astype(img.dtype)
    lut_val = np.clip(x * r[2], 0, 255).astype(img.dtype)
    hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def augment_motion_blur(img: np.ndarray, max_kernel: int = 5) -> np.ndarray:
    """随机方向线性运动模糊，模拟高速横飞无人机的拖影退化（不改变 GT 框）。"""
    k = int(random.choice([k for k in range(3, max(3, int(max_kernel)) + 1, 2)]))
    kernel = np.zeros((k, k), dtype=np.float32)
    angle_deg = random.uniform(0.0, 180.0)
    center = (k - 1) / 2.0
    kernel[int(round(center)), :] = 1.0
    rot = cv2.getRotationMatrix2D((center, center), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    s = float(kernel.sum())
    if s > 0:
        kernel /= s
    return cv2.filter2D(img, -1, kernel)


class YoloDetDataset(Dataset):
    def __init__(
        self,
        img_dir: Path,
        label_dir: Path,
        image_size: int,
        *,
        train: bool,
        mosaic_prob: float = 0.0,
        fliplr: float = 0.0,
        hsv_h: float = 0.0,
        hsv_s: float = 0.0,
        hsv_v: float = 0.0,
        motion_blur_prob: float = 0.0,
        motion_blur_max_k: int = 5,
    ) -> None:
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        if not self.img_dir.is_dir():
            raise FileNotFoundError(f"图片目录不存在: {self.img_dir}")
        self.paths = sorted(p for p in self.img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not self.paths:
            raise FileNotFoundError(f"{self.img_dir} 中没有图片")
        self.image_size = image_size
        self.train = train
        self.mosaic_prob = mosaic_prob if train else 0.0
        self.fliplr = fliplr if train else 0.0
        self.hsv_h = hsv_h if train else 0.0
        self.hsv_s = hsv_s if train else 0.0
        self.hsv_v = hsv_v if train else 0.0
        self.motion_blur_prob = motion_blur_prob if train else 0.0
        self.motion_blur_max_k = int(motion_blur_max_k)

    def __len__(self) -> int:
        return len(self.paths)

    def _load(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        path = self.paths[index]
        img = cv2.imread(str(path))
        if img is None:
            raise IOError(f"无法读取图片: {path}")
        return img, read_yolo_labels(self.label_dir / f"{path.stem}.txt")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        size = self.image_size
        if self.mosaic_prob > 0 and random.random() < self.mosaic_prob:
            picks = [index] + [random.randrange(len(self.paths)) for _ in range(3)]
            loaded = [self._load(i) for i in picks]
            img, labels = mosaic([x[0] for x in loaded], [x[1] for x in loaded], img_size=size)
        else:
            img, raw_labels = self._load(index)
            img, labels = letterbox(img, raw_labels, size)

        if self.hsv_h > 0 or self.hsv_s > 0 or self.hsv_v > 0:
            img = augment_hsv(img, self.hsv_h, self.hsv_s, self.hsv_v)
        if self.motion_blur_prob > 0 and random.random() < self.motion_blur_prob:
            img = augment_motion_blur(img, self.motion_blur_max_k)
        if self.fliplr > 0 and random.random() < self.fliplr:
            img = img[:, ::-1].copy()
            if len(labels):
                labels[:, 1] = 1.0 - labels[:, 1]

        rgb = np.ascontiguousarray(img[..., ::-1])
        return torch.from_numpy(rgb).permute(2, 0, 1), torch.from_numpy(labels.astype(np.float32))


def collate_fn(batch: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    imgs, labels = zip(*batch)
    targets = [
        torch.cat((torch.full((len(lab), 1), float(i)), lab), dim=1) for i, lab in enumerate(labels)
    ]
    return torch.stack(imgs, 0), torch.cat(targets, 0)
