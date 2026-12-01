"""数据模块：synthetic 冒烟 + andi41（project_3 DFSC npz）真实脑网络。

支持 ``dataset.train_ratio``（Fig.6）：按比例子采样训练集。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .config import PROJECT_DIR, ROOT

# andi41 划分缓存，保证 train/val/test 三次 build 用同一套下标
_ANDI41_SPLIT_CACHE: dict[tuple, dict[str, list[int]]] = {}

DEFAULT_ANDI41_CANDIDATES = (
    ROOT / "experiments/classification/project1_ADNI/data/andi41_dfsc_train.npz",
    Path(r"F:/MRI/project_3/connectome/andi41_dfsc_train.npz"),
    PROJECT_DIR / "data" / "andi41_dfsc_train.npz",
)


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

    inter_den = A_inter.flatten(1).sum(dim=1) / float(max(N * N, 1))  # [B]
    feat_mu = X.mean(dim=(1, 2))
    score = 1.5 * inter_den + 0.35 * feat_mu
    y = torch.zeros(B, dtype=torch.long)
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

        score_t = torch.tensor(scores, dtype=torch.float32)
        if num_classes == 2:
            thr = score_t.median()
            y_all = (score_t > thr).long()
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


def aal116_hemisphere_masks(num_nodes: int = 116) -> tuple[torch.Tensor, torch.Tensor]:
    """AAL116：名称 ``*_L`` / ``*_R``；Vermis 等中线并入左半球，避免边被丢弃。"""
    if num_nodes != 116:
        mask_left = torch.zeros(num_nodes, dtype=torch.bool)
        mask_right = torch.zeros(num_nodes, dtype=torch.bool)
        mask_left[: num_nodes // 2] = True
        mask_right[num_nodes // 2 :] = True
        return mask_left, mask_right

    names_path = Path(r"F:/MRI/project_3/resources/aal_spm12/aal/atlas/AAL_nodes_1to116.txt")
    mask_left = torch.zeros(116, dtype=torch.bool)
    mask_right = torch.zeros(116, dtype=torch.bool)
    if names_path.is_file():
        idx = 0
        for line in names_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            name = parts[1] if len(parts) > 1 else parts[0]
            if name.endswith("_R"):
                mask_right[idx] = True
            else:
                # *_L 与 Vermis_* → 左
                mask_left[idx] = True
            idx += 1
            if idx >= 116:
                break
        if int(mask_left.sum() + mask_right.sum()) != 116:
            raise RuntimeError(f"AAL mask 解析异常: L={int(mask_left.sum())} R={int(mask_right.sum())}")
        return mask_left, mask_right

    # 回退：1-based 奇数 L、偶数 R；109–116 Vermis → L
    for i in range(108):
        if i % 2 == 0:
            mask_left[i] = True
        else:
            mask_right[i] = True
    mask_left[108:] = True
    return mask_left, mask_right


def resolve_andi41_npz(ds_cfg: Mapping[str, Any]) -> Path:
    """解析 andi41 npz 路径。"""
    raw = str(ds_cfg.get("data_dir") or "").strip()
    data_file = str(ds_cfg.get("data_file") or "andi41_dfsc_train.npz").strip()
    candidates: list[Path] = []
    if raw:
        p = Path(raw)
        if p.is_file():
            candidates.append(p)
        else:
            candidates.append(p / data_file)
    candidates.extend(DEFAULT_ANDI41_CANDIDATES)
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(
        "找不到 andi41_dfsc_train.npz。请设置 dataset.data_dir，或放到:\n"
        + "\n".join(f"  - {c}" for c in DEFAULT_ANDI41_CANDIDATES)
    )


def sync_andi41_dataset_dims(cfg: dict[str, Any]) -> Path:
    """根据 npz 写回 num_nodes / in_channels / num_classes，供 build_model 使用。"""
    ds = cfg.setdefault("dataset", {})
    npz_path = resolve_andi41_npz(ds)
    with np.load(npz_path, allow_pickle=True) as raw:
        x = raw["X"]
        y = raw["y"]
    if x.ndim != 4:
        raise ValueError(f"期望 X 形状 [S,T+1,N,N]，得到 {x.shape}")
    n = int(x.shape[-1])
    ds["num_nodes"] = n
    # 节点特征 = 平均 FC 的每一行 → C0 = N
    ds["in_channels"] = n
    ds["num_classes"] = int(max(2, len(np.unique(y))))
    ds["data_dir"] = str(npz_path.parent)
    ds["data_file"] = npz_path.name
    return npz_path


def _sc_to_intra_inter(
    sc: np.ndarray,
    mask_left: torch.Tensor,
    mask_right: torch.Tensor,
    *,
    edge_thresh: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """SC [N,N] → A/E intra & inter。"""
    sc_t = torch.as_tensor(sc, dtype=torch.float32)
    sc_t = 0.5 * (sc_t + sc_t.T)
    sc_t.fill_diagonal_(0.0)
    n = sc_t.size(0)
    ml = mask_left.float().view(n, 1)
    mr = mask_right.float().view(n, 1)
    same = ml @ ml.T + mr @ mr.T
    diff = ml @ mr.T + mr @ ml.T

    e_intra = sc_t * same
    e_inter = sc_t * diff
    a_intra = (e_intra > edge_thresh).float()
    a_inter = (e_inter > edge_thresh).float()
    # 保证至少有一条跨半球边，避免 UCN 退化
    if float(a_inter.sum()) <= 0:
        # 取 |SC| 跨半球最大的一对
        cand = sc_t.abs() * diff
        flat = cand.view(-1)
        idx = int(torch.argmax(flat).item())
        i, j = divmod(idx, n)
        a_inter[i, j] = 1.0
        a_inter[j, i] = 1.0
        e_inter[i, j] = max(float(sc_t[i, j].abs()), 1e-3)
        e_inter[j, i] = e_inter[i, j]
    return a_intra, a_inter, e_intra, e_inter


def _fc_node_features(mats: np.ndarray, mode: str = "mean") -> torch.Tensor:
    """mats [T+1,N,N]：index0=SC，其后为 FC 段 → X [N,C0]。"""
    fc = mats[1:].astype(np.float32)  # [T,N,N]
    if mode == "last":
        feat = fc[-1]
    elif mode == "mean":
        feat = fc.mean(axis=0)
    else:
        raise ValueError(f"未知 fc_feature={mode!r}，可选 mean/last")
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(feat, 0.0)
    return torch.from_numpy(feat.astype(np.float32))


class Andi41HebrainDataset(Dataset):
    """project_3 ``andi41_dfsc_train.npz`` → HebrainGNN 单样本字典。

    X: 平均（或末段）FC 矩阵行，形状 [N, N]
    边: SC 拆成半球内 / 半球间 A 与 E
    """

    def __init__(
        self,
        npz_path: str | Path,
        *,
        indices: list[int] | None = None,
        fc_feature: str = "mean",
        edge_thresh: float = 0.0,
    ):
        npz_path = Path(npz_path)
        raw = np.load(npz_path, allow_pickle=True)
        self.X_all = np.asarray(raw["X"], dtype=np.float32)
        self.y_all = np.asarray(raw["y"]).astype(np.int64)
        self.subject_ids = [str(s) for s in raw["subject_ids"]]
        raw.close()

        if self.X_all.ndim != 4:
            raise ValueError(f"X 期望 [S,T+1,N,N]，得到 {self.X_all.shape}")
        self.num_nodes = int(self.X_all.shape[-1])
        self.in_channels = self.num_nodes
        self.fc_feature = fc_feature
        self.edge_thresh = float(edge_thresh)

        self.mask_left, self.mask_right = aal116_hemisphere_masks(self.num_nodes)
        if indices is None:
            self.indices = list(range(len(self.y_all)))
        else:
            self.indices = list(indices)

        self.samples: list[dict[str, torch.Tensor]] = []
        for i in self.indices:
            mats = self.X_all[i]
            x = _fc_node_features(mats, mode=fc_feature)
            a_intra, a_inter, e_intra, e_inter = _sc_to_intra_inter(
                mats[0], self.mask_left, self.mask_right, edge_thresh=self.edge_thresh
            )
            self.samples.append(
                {
                    "X": x,
                    "A_intra": a_intra,
                    "A_inter": a_inter,
                    "E_intra": e_intra,
                    "E_inter": e_inter,
                    "y": torch.tensor(int(self.y_all[i]), dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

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


def _stratified_split_indices(
    y: np.ndarray,
    *,
    seed: int,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, list[int]]:
    """按类别分层划分 train/val/test。"""
    y = np.asarray(y).astype(np.int64)
    rng = np.random.default_rng(seed)
    val_ratio = float(max(val_ratio, 0.0))
    test_ratio = float(max(test_ratio, 0.0))
    if val_ratio + test_ratio >= 1.0:
        raise ValueError(f"val_ratio+test_ratio 过大: {val_ratio}+{test_ratio}")

    train, val, test = [], [], []
    for cls in sorted(np.unique(y).tolist()):
        idxs = np.where(y == cls)[0]
        rng.shuffle(idxs)
        n = len(idxs)
        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))
        # 极小类：至少留 1 个给 train
        if n - n_test - n_val < 1:
            n_test = min(n_test, max(0, n - 1))
            n_val = min(n_val, max(0, n - 1 - n_test))
        test.extend(idxs[:n_test].tolist())
        val.extend(idxs[n_test : n_test + n_val].tolist())
        train.extend(idxs[n_test + n_val :].tolist())

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    if not train:
        raise RuntimeError("andi41 划分后训练集为空")
    if not val:
        val = train[:1]
    if not test:
        test = train[:1]
    return {"train": train, "val": val, "test": test}


def _andi41_splits(ds_cfg: Mapping[str, Any], seed: int) -> tuple[Path, dict[str, list[int]]]:
    npz_path = resolve_andi41_npz(ds_cfg)
    val_ratio = float(ds_cfg.get("val_ratio", 0.15))
    test_ratio = float(ds_cfg.get("test_ratio", 0.15))
    key = (str(npz_path), int(seed), val_ratio, test_ratio)
    if key not in _ANDI41_SPLIT_CACHE:
        with np.load(npz_path, allow_pickle=True) as raw:
            y = np.asarray(raw["y"])
        _ANDI41_SPLIT_CACHE[key] = _stratified_split_indices(
            y, seed=seed, val_ratio=val_ratio, test_ratio=test_ratio
        )
    return npz_path, _ANDI41_SPLIT_CACHE[key]


def build_dataloader(cfg: Mapping[str, Any], *, split: str = "train") -> DataLoader:
    ds_cfg = cfg["dataset"]
    name = str(ds_cfg.get("dataset_name", "synthetic")).lower()
    seed = int(cfg.get("train", {}).get("seed", 0))

    if name in {"andi41", "andi41_dfsc", "real_andi41"}:
        npz_path, splits = _andi41_splits(ds_cfg, seed)
        if split not in splits:
            raise KeyError(f"未知 split={split!r}")
        dataset = Andi41HebrainDataset(
            npz_path,
            indices=splits[split],
            fc_feature=str(ds_cfg.get("fc_feature", "mean")),
            edge_thresh=float(ds_cfg.get("edge_thresh", 0.0)),
        )
        if split == "train":
            ratio = float(ds_cfg.get("train_ratio", 1.0))
            if ratio < 1.0:
                idxs = _subset_indices(len(dataset), ratio, seed=seed + 7)
                dataset_for_loader: Dataset = Subset(dataset, idxs)
            else:
                dataset_for_loader = dataset
        else:
            dataset_for_loader = dataset
        base = dataset
        return DataLoader(
            dataset_for_loader,
            batch_size=int(ds_cfg.get("batch_size", 8)),
            shuffle=(split == "train"),
            num_workers=int(ds_cfg.get("num_workers", 0)),
            collate_fn=lambda b: collate_brain_graphs(b, base.mask_left, base.mask_right),
        )

    if name != "synthetic":
        raise NotImplementedError(
            f"未知 dataset_name={name!r}。可选: synthetic, andi41"
        )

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

    if split == "train":
        ratio = float(ds_cfg.get("train_ratio", 1.0))
        if ratio < 1.0:
            idxs = _subset_indices(len(dataset), ratio, seed=seed + 7)
            dataset_for_loader = Subset(dataset, idxs)
        else:
            dataset_for_loader = dataset
    else:
        dataset_for_loader = dataset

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
