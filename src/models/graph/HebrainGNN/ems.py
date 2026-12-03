"""EMS（公式 11）：边类型平均激活强度。

EMS_r = (1/T) Σ_t (1/N) Σ_i z_i^r

实现约定：
- z_i^r 取边类型 r 的 head 输出向量之通道均值绝对值：mean_c |h_{i,c}^r|
- adj_list 顺序固定为 [intra, inter] → EMS_intra / EMS_inter
- 波动阴影：对各受试者图级均值 (1/N)Σ_i z_i^r 再求 mean±std
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


EDGE_TYPE_NAMES = ("intra", "inter")  # index 0 / 1


def node_activation(msg: torch.Tensor) -> torch.Tensor:
    """向量 z_i^r → 标量激活。msg: [B, N, C] -> [B, N]"""
    return msg.abs().mean(dim=-1)


def subject_ems(msg: torch.Tensor) -> torch.Tensor:
    """单边类型：每个受试者的 (1/N)Σ_i z_i^r。msg: [B,N,C] -> [B]"""
    return node_activation(msg).mean(dim=-1)


def summarize_ems(values: torch.Tensor) -> dict[str, float]:
    """values: [T] 受试者级 EMS → mean/std（公式 11 的 1/T 平均 + 波动）。"""
    if values.numel() == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {
        "mean": float(values.mean().item()),
        "std": float(values.std(unbiased=False).item()) if values.numel() > 1 else 0.0,
        "n": int(values.numel()),
    }


@torch.no_grad()
def collect_layer_ems(
    hbn: nn.Module,
    x: torch.Tensor,
    adj_list: list[torch.Tensor],
    edge_weight_list: list[torch.Tensor],
) -> list[dict[str, torch.Tensor]]:
    """
    对一个 batch 收集每层、各边类型的受试者级 EMS。

    return: 长度 L 的 list；
      每项 {"intra": [B], "inter": [B], ...}
    """
    if not hasattr(hbn, "forward_with_edge_msgs"):
        raise TypeError("hbn 需要实现 forward_with_edge_msgs")
    _, layer_msgs = hbn.forward_with_edge_msgs(x, adj_list, edge_weight_list)
    out: list[dict[str, torch.Tensor]] = []
    for msgs in layer_msgs:
        entry: dict[str, torch.Tensor] = {}
        for r, name in enumerate(EDGE_TYPE_NAMES):
            if r >= len(msgs):
                break
            entry[name] = subject_ems(msgs[r])  # [B]
        out.append(entry)
    return out


@torch.no_grad()
def evaluate_ems_loader(
    model: nn.Module,
    loader,
    device: torch.device,
    *,
    limit_batches: int = 0,
    move_batch=None,
) -> dict[str, Any]:
    """
    在 DataLoader 上估计各层 EMS_intra / EMS_inter。

    return 结构::
      {
        "layers": [
          {"intra": {"mean", "std", "n"}, "inter": {...}},
          ...
        ]
      }
    """
    model.eval()
    hbn = model.hbn if hasattr(model, "hbn") else model
    per_layer: list[dict[str, list[torch.Tensor]]] = []

    for bi, batch in enumerate(loader):
        if limit_batches and bi >= limit_batches:
            break
        if move_batch is not None:
            batch = move_batch(batch, device)
        else:
            batch = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else [t.to(device) for t in v] if isinstance(v, list) else v)
                for k, v in batch.items()
            }
        layer_ems = collect_layer_ems(
            hbn, batch["X"], batch["adj_list"], batch["edge_weight_list"]
        )
        if not per_layer:
            per_layer = [{k: [] for k in layer_ems[0]} for _ in layer_ems]
        for li, entry in enumerate(layer_ems):
            for name, vals in entry.items():
                per_layer[li][name].append(vals.detach().cpu())

    layers_out = []
    for li, bucket in enumerate(per_layer):
        layer_stat = {}
        for name, chunks in bucket.items():
            cat = torch.cat(chunks, dim=0) if chunks else torch.empty(0)
            layer_stat[name] = summarize_ems(cat)
        layers_out.append(layer_stat)
    return {"layers": layers_out}
