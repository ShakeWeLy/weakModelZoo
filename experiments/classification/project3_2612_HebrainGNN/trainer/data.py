"""数据模块：当前提供 synthetic 异构脑网络；真实 DTI/fMRI 待接通。"""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch.utils.data import DataLoader, Dataset


def make_synthetic_batch(
    B: int,
    N: int,
    C0: int,
    *,
    num_classes: int = 2,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> dict[str, torch.Tensor | list[torch.Tensor]]:
    """构造单个随机 batch（冒烟 / 形状校验）。"""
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
    y = torch.randint(0, num_classes, (B,), generator=g)

    return {
        "X": X.to(device),
        "adj_list": [A_intra.to(device), A_inter.to(device)],
        "edge_weight_list": [E_intra.to(device), E_inter.to(device)],
        "mask_left": mask_left.to(device),
        "mask_right": mask_right.to(device),
        "y": y.to(device),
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

        # 预生成，保证可复现
        batches = []
        for i in range(num_samples):
            one = make_synthetic_batch(
                1,
                num_nodes,
                in_channels,
                num_classes=num_classes,
                seed=seed + i + 1,
            )
            batches.append(
                {
                    "X": one["X"].squeeze(0),
                    "A_intra": one["adj_list"][0].squeeze(0),
                    "A_inter": one["adj_list"][1].squeeze(0),
                    "E_intra": one["edge_weight_list"][0].squeeze(0),
                    "E_inter": one["edge_weight_list"][1].squeeze(0),
                    "y": one["y"].squeeze(0),
                }
            )
        self.samples = batches

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.samples[idx]


def collate_brain_graphs(batch: list[dict[str, torch.Tensor]], mask_left: torch.Tensor, mask_right: torch.Tensor) -> dict:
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
    )
    return DataLoader(
        dataset,
        batch_size=int(ds_cfg.get("batch_size", 8)),
        shuffle=(split == "train"),
        num_workers=int(ds_cfg.get("num_workers", 0)),
        collate_fn=lambda b: collate_brain_graphs(b, dataset.mask_left, dataset.mask_right),
    )


def build_datamodule(cfg: Mapping[str, Any]) -> dict[str, DataLoader]:
    return {
        "train": build_dataloader(cfg, split="train"),
        "val": build_dataloader(cfg, split="val"),
    }
