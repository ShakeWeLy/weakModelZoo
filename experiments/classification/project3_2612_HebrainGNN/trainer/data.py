"""数据模块：当前提供 synthetic 异构脑网络；真实 DTI/fMRI 待接通。

支持 ``dataset.train_ratio``（Fig.6）：按比例子采样训练集。
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch.utils.data import DataLoader, Dataset, Subset


def make_synthetic_batch(
    B: int,
    N: int,
    C0: int,
    *,
    num_classes: int = 2,
    device: torch.device | str = "cpu",
    seed: int = 0,
    label_noise: float = 0.15,
) -> dict[str, torch.Tensor | list[torch.Tensor]]:
    """构造单个随机 batch。

    标签与「跨半球边密度 + 特征均值」弱相关，便于 Fig.6 冒烟时看出预训练增益。
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    device = torch.device(device)

    mask_left = torch.zeros(N, dtype=torch.bool)
    mask_right = torch.zeros(N, dtype=torch.bool)
    mask_left[: N // 2] = True
    mask_right[N // 2 :] = True

    X = torch.randn(B, N, C0, generator=g)

    A = (torch.rand(B, N, N, generator=g) > 0.85).float()
    A = torch.maximum(A, A.transpose(1, 2))
    eye = torch.eye(N).unsqueeze(0)
    A = A * (1.0 - eye)

    ml = mask_left.float().view(1, N, 1)
    mr = mask_right.float().view(1, N, 1)
    same = ml @ ml.transpose(1, 2) + mr @ mr.transpose(1, 2)
    diff = ml @ mr.transpose(1, 2) + mr @ ml.transpose(1, 2)

    A_intra = A * same
    A_inter = A * diff
    for b in range(B):
        i = int(torch.randint(0, max(N // 2, 1), (1,), generator=g))
        j = int(torch.randint(N // 2, N, (1,), generator=g)) if N > 1 else 0
        A_inter[b, i, j] = 1.0
        A_inter[b, j, i] = 1.0

    E_intra = A_intra * torch.rand(B, N, N, generator=g)
    E_inter = A_inter * torch.rand(B, N, N, generator=g)

    # 弱监督信号（供 Fig.6 冒烟）：跨半球边密度 + 特征均值
    # 注意：单样本构造时不能用 batch 内 median（恒为该类内唯一值）
    inter_den = A_inter.flatten(1).sum(dim=1) / float(max(N * N, 1))  # [B]
    feat_mu = X.mean(dim=(1, 2))
    score = 1.5 * inter_den + 0.35 * feat_mu
    y = torch.zeros(B, dtype=torch.long)
    # 占位；真正阈值在 Dataset 级完成（见 SyntheticBrainGraphDataset）
    _ = score, label_noise, num_classes

    return {
        "X": X.to(device),
        "adj_list": [A_intra.to(device), A_inter.to(device)],
        "edge_weight_list": [E_intra.to(device), E_inter.to(device)],
        "mask_left": mask_left.to(device),
        "mask_right": mask_right.to(device),
        "y": y.to(device),
        "score": score.to(device),
    }


class SyntheticBrainGraphDataset(Dataset):
    """每个 sample 是一个受试者图；半球掩码跨样本共享。"""

    def __init__(
        self,
        num_samples: int,
        num_nodes: int,
        in_channels: int,
        num_classes: int = 2,
        seed: int = 0,
        label_noise: float = 0.15,
    ):
        self.num_samples = num_samples
        self.num_nodes = num_nodes
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.seed = seed

        mask_left = torch.zeros(num_nodes, dtype=torch.bool)
        mask_right = torch.zeros(num_nodes, dtype=torch.bool)
        mask_left[: num_nodes // 2] = True
        mask_right[num_nodes // 2 :] = True
        self.mask_left = mask_left
        self.mask_right = mask_right

        batches = []
        scores = []
        for i in range(num_samples):
            one = make_synthetic_batch(
                1,
                num_nodes,
                in_channels,
                num_classes=num_classes,
                seed=seed + i + 1,
                label_noise=label_noise,
            )
            batches.append(
                {
                    "X": one["X"].squeeze(0),
                    "A_intra": one["adj_list"][0].squeeze(0),
                    "A_inter": one["adj_list"][1].squeeze(0),
                    "E_intra": one["edge_weight_list"][0].squeeze(0),
                    "E_inter": one["edge_weight_list"][1].squeeze(0),
                }
            )
            scores.append(float(one["score"].squeeze(0).item()))

        # 全库中位数阈值 → 二分类，再加标签噪声（保证两类都有）
        score_t = torch.tensor(scores, dtype=torch.float32)
        if num_classes == 2:
            thr = score_t.median()
            y_all = (score_t > thr).long()
            # 若偶然单类，强制按分数排序切一半
            if int(y_all.unique().numel()) < 2 and num_samples >= 2:
                order = torch.argsort(score_t)
                y_all = torch.zeros(num_samples, dtype=torch.long)
                y_all[order[num_samples // 2 :]] = 1
            if label_noise > 0:
                g = torch.Generator().manual_seed(seed + 99)
                flip = torch.rand(num_samples, generator=g) < label_noise
                y_all = torch.where(flip, 1 - y_all, y_all)
        else:
            g = torch.Generator().manual_seed(seed + 99)
            y_all = torch.randint(0, num_classes, (num_samples,), generator=g)

        for i, b in enumerate(batches):
            b["y"] = y_all[i]
        self.samples = batches

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.samples[idx]


def collate_brain_graphs(
    batch: list[dict[str, torch.Tensor]],
    mask_left: torch.Tensor,
    mask_right: torch.Tensor,
) -> dict:
    return {
        "X": torch.stack([b["X"] for b in batch], dim=0),
        "adj_list": [
            torch.stack([b["A_intra"] for b in batch], dim=0),
            torch.stack([b["A_inter"] for b in batch], dim=0),
        ],
        "edge_weight_list": [
            torch.stack([b["E_intra"] for b in batch], dim=0),
            torch.stack([b["E_inter"] for b in batch], dim=0),
        ],
        "mask_left": mask_left,
        "mask_right": mask_right,
        "y": torch.stack([b["y"] for b in batch], dim=0),
    }


def _subset_indices(n: int, ratio: float, seed: int) -> list[int]:
    """按 ratio 子采样下标（至少 1 个）。"""
    ratio = float(max(min(ratio, 1.0), 1e-6))
    k = max(1, int(round(n * ratio)))
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    return perm[:k]


def build_dataloader(cfg: Mapping[str, Any], *, split: str = "train") -> DataLoader:
    ds_cfg = cfg["dataset"]
    name = str(ds_cfg.get("dataset_name", "synthetic")).lower()
    if name != "synthetic":
        raise NotImplementedError(
            f"真实数据管线尚未接通（dataset_name={name!r}）。"
            "请先用 dataset_name=synthetic 或实现 DTI/fMRI loader。"
        )

    seed = int(cfg.get("train", {}).get("seed", 0))
    if split == "val":
        seed = seed + 10_000
    elif split == "test":
        seed = seed + 20_000

    dataset = SyntheticBrainGraphDataset(
        num_samples=int(ds_cfg.get("num_samples", 32)),
        num_nodes=int(ds_cfg.get("num_nodes", 90)),
        in_channels=int(ds_cfg.get("in_channels", 64)),
        num_classes=int(ds_cfg.get("num_classes", 2)),
        seed=seed,
        label_noise=float(ds_cfg.get("label_noise", 0.15)),
    )

    # Fig.6：仅对 train split 按 train_ratio 子采样
    if split == "train":
        ratio = float(ds_cfg.get("train_ratio", 1.0))
        if ratio < 1.0:
            idxs = _subset_indices(len(dataset), ratio, seed=seed + 7)
            dataset_for_loader: Dataset = Subset(dataset, idxs)
        else:
            dataset_for_loader = dataset
    else:
        dataset_for_loader = dataset

    # Subset 需从底层拿 mask
    base = dataset
    return DataLoader(
        dataset_for_loader,
        batch_size=int(ds_cfg.get("batch_size", 8)),
        shuffle=(split == "train"),
        num_workers=int(ds_cfg.get("num_workers", 0)),
        collate_fn=lambda b: collate_brain_graphs(b, base.mask_left, base.mask_right),
    )


def build_datamodule(cfg: Mapping[str, Any]) -> dict[str, DataLoader]:
    return {
        "train": build_dataloader(cfg, split="train"),
        "val": build_dataloader(cfg, split="val"),
        "test": build_dataloader(cfg, split="test"),
    }
