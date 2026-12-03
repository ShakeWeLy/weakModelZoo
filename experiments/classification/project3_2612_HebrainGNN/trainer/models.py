"""模型注册表：``configs/models/<x>.toml`` 中 ``[model].arch`` 选择这里的条目。"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Mapping

import torch.nn as nn

from .config import ROOT


@dataclass(frozen=True)
class ModelSpec:
    module_path: str
    class_name: str
    note: str = ""


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "hebraingnn": ModelSpec(
        module_path="src/models/graph/HebrainGNN/model.py",
        class_name="HebrainGNN",
        note="异构 HBN + UCN + readout + SoftmaxMLP",
    ),
    "hebraingnn_homo": ModelSpec(
        module_path="src/models/graph/HebrainGNN/model.py",
        class_name="HebrainGNN",
        note="同构对照：HBN 边类型共享参数（Fig.5 右列）",
    ),
}


def build_model(cfg: Mapping[str, Any]) -> nn.Module:
    arch = str(cfg["model"]["arch"])
    if arch not in MODEL_REGISTRY:
        raise KeyError(f"未知 arch={arch!r}，已注册: {sorted(MODEL_REGISTRY)}")

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from src.models.graph.HebrainGNN import HebrainGNN  # noqa: WPS433

    ds = cfg["dataset"]
    params = dict(cfg["model"].get("params", {}))
    homogeneous = bool(params.pop("homogeneous", arch.endswith("_homo")))
    return HebrainGNN(
        in_channels=int(ds.get("in_channels", params.pop("in_channels", 64))),
        hidden_dim=int(params.pop("hidden_dim", 64)),
        num_classes=int(ds.get("num_classes", params.pop("num_classes", 2))),
        num_nodes=int(ds.get("num_nodes", params.pop("num_nodes", 90))),
        num_edge_type=int(params.pop("num_edge_type", 2)),
        num_hbn_layers=int(params.pop("num_hbn_layers", 2)),
        sgc_k=int(params.pop("sgc_k", 2)),
        num_paths=int(params.pop("num_paths", 2)),
        dropout=float(params.pop("dropout", 0.5)),
        residual_outside_act=bool(params.pop("residual_outside_act", True)),
        use_sparse_ucn=bool(params.pop("use_sparse_ucn", False)),
        homogeneous=homogeneous,
    )
