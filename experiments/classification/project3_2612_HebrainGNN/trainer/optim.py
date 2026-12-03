"""优化器构建。"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import torch
from torch import nn


def build_optimizer(
    params: Iterable[nn.Parameter] | nn.Module,
    cfg: Mapping[str, Any],
) -> torch.optim.Optimizer:
    hp = cfg["hyperparameters"]
    name = str(hp.get("optimizer", "adam")).lower()
    lr = float(hp.get("learning_rate", 1e-3))
    wd = float(hp.get("weight_decay", 0.0))
    param_iter = params.parameters() if isinstance(params, nn.Module) else params
    param_list = [p for p in param_iter if p.requires_grad]
    if name == "sgd":
        return torch.optim.SGD(
            param_list,
            lr=lr,
            momentum=float(hp.get("momentum", 0.9)),
            weight_decay=wd,
        )
    if name == "adam":
        return torch.optim.Adam(param_list, lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(param_list, lr=lr, weight_decay=wd)
    raise ValueError(f"未知 optimizer: {name}")
