"""Report YOLO11 module parameters, FLOPs estimates, and repeated latency.

Supports both coarse stage-level reporting and fine-grained hierarchical
decomposition of Backbone stages (including Stage5 Conv / C3k2+C3K / SPPF /
C2PSA+PSABlock+Attention), Neck blocks, and Detect Head branches, while
remaining compatible with both current ``PSABlock`` (``attn``) and
``PSABlockLegacy`` (``attention`` + ``shortcut``) checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.analysis import count_parameters, measure_module_cost  # noqa: E402
from src.models.detection.YOLO.yolo11_common import PSABlockLegacy  # noqa: E402
from trainer.models import build_model  # noqa: E402


# Hierarchical module specification: (label, module_path, kind, parent_module_path)
# module_path == "" denotes the root YOLO11 model.
COARSE_COST_MODULES: tuple[tuple[str, str, str, str], ...] = (
    ("Full Model (YOLO11)", "", "model", ""),
    ("Backbone", "backbone", "group", ""),
    ("Neck", "neck", "group", ""),
    ("Detect Head", "detect", "group", ""),
    ("Backbone/stage1 (stem)", "backbone.stem", "stage", "backbone"),
    ("Backbone/stage2", "backbone.stage2", "stage", "backbone"),
    ("Backbone/stage3", "backbone.stage3", "stage", "backbone"),
    ("Backbone/stage4", "backbone.stage4", "stage", "backbone"),
    ("Backbone/stage5", "backbone.stage5", "stage", "backbone"),
    ("Backbone/stage5/conv", "backbone.stage5.0", "stage5_block", "backbone.stage5"),
    ("Backbone/stage5/c3k2", "backbone.stage5.1", "stage5_block", "backbone.stage5"),
    ("Backbone/stage5/sppf", "backbone.stage5.2", "stage5_block", "backbone.stage5"),
    ("Backbone/stage5/c2psa", "backbone.stage5.3", "stage5_block", "backbone.stage5"),
)


def _c2psa_specs(modules: dict[str, nn.Module]) -> list[tuple[str, str, str, str]]:
    """Build C2PSA breakdown specs supporting both PSABlock (.attn) and PSABlockLegacy (.attention)."""
    specs: list[tuple[str, str, str, str]] = [
        ("Backbone/stage5/c2psa.cv1", "backbone.stage5.3.cv1", "leaf", "backbone.stage5.3"),
    ]
    for psa in ("psa1", "psa2"):
        p_path = f"backbone.stage5.3.{psa}"
        p_lbl = f"Backbone/stage5/c2psa.{psa}"
        specs.append((f"{p_lbl} (PSABlock)", p_path, "block", "backbone.stage5.3"))

        attn_attr = "attn" if f"{p_path}.attn" in modules else "attention"
        a_path = f"{p_path}.{attn_attr}"
        a_lbl = f"{p_lbl}.{attn_attr}"
        if a_path in modules:
            specs.extend([
                (a_lbl, a_path, "subblock", p_path),
                (f"{a_lbl}.qkv", f"{a_path}.qkv", "leaf", a_path),
                (f"{a_lbl}.cv_residual", f"{a_path}.cv_residual", "leaf", a_path),
            ])

        f_path = f"{p_path}.ffn"
        f_lbl = f"{p_lbl}.ffn"
        if f_path in modules:
            specs.extend([
                (f_lbl, f_path, "subblock", p_path),
                (f"{f_lbl}.0", f"{f_path}.0", "leaf", f_path),
                (f"{f_lbl}.1", f"{f_path}.1", "leaf", f_path),
            ])

        sc_path = f"{p_path}.shortcut"
        if sc_path in modules:
            specs.append((f"{p_lbl}.shortcut", sc_path, "leaf", p_path))

    specs.append(("Backbone/stage5/c2psa.cv2", "backbone.stage5.3.cv2", "leaf", "backbone.stage5.3"))
    return [item for item in specs if item[1] in modules]


STATIC_SUBMODULE_SPECS_BEFORE_C2PSA: tuple[tuple[str, str, str, str], ...] = (
    # ---- Backbone Stage 2 (/4, 160x160) ----
    ("Backbone/stage2/0_down_conv", "backbone.stage2.0", "substage", "backbone.stage2"),
    ("Backbone/stage2/1_c3k2", "backbone.stage2.1", "substage", "backbone.stage2"),
    ("Backbone/stage2/1_c3k2.cv1", "backbone.stage2.1.cv1", "leaf", "backbone.stage2.1"),
    ("Backbone/stage2/1_c3k2.m.0 (Bottleneck)", "backbone.stage2.1.m.0", "block", "backbone.stage2.1"),
    ("Backbone/stage2/1_c3k2.cv2", "backbone.stage2.1.cv2", "leaf", "backbone.stage2.1"),
    # ---- Backbone Stage 3 (/8, P3 80x80) ----
    ("Backbone/stage3/0_down_conv", "backbone.stage3.0", "substage", "backbone.stage3"),
    ("Backbone/stage3/1_c3k2", "backbone.stage3.1", "substage", "backbone.stage3"),
    ("Backbone/stage3/1_c3k2.cv1", "backbone.stage3.1.cv1", "leaf", "backbone.stage3.1"),
    ("Backbone/stage3/1_c3k2.m.0 (Bottleneck)", "backbone.stage3.1.m.0", "block", "backbone.stage3.1"),
    ("Backbone/stage3/1_c3k2.cv2", "backbone.stage3.1.cv2", "leaf", "backbone.stage3.1"),
    # ---- Backbone Stage 4 (/16, P4 40x40) ----
    ("Backbone/stage4/0_down_conv", "backbone.stage4.0", "substage", "backbone.stage4"),
    ("Backbone/stage4/1_c3k2", "backbone.stage4.1", "substage", "backbone.stage4"),
    ("Backbone/stage4/1_c3k2.cv1", "backbone.stage4.1.cv1", "leaf", "backbone.stage4.1"),
    ("Backbone/stage4/1_c3k2.m.0 (Bottleneck)", "backbone.stage4.1.m.0", "block", "backbone.stage4.1"),
    ("Backbone/stage4/1_c3k2.cv2", "backbone.stage4.1.cv2", "leaf", "backbone.stage4.1"),
    # ---- Backbone Stage 5 (/32, P5 20x20): C3k2/C3K + SPPF ----
    ("Backbone/stage5/c3k2.cv1", "backbone.stage5.1.cv1", "leaf", "backbone.stage5.1"),
    ("Backbone/stage5/c3k2.m.0 (C3K)", "backbone.stage5.1.m.0", "block", "backbone.stage5.1"),
    ("Backbone/stage5/c3k2.m.0.cv1", "backbone.stage5.1.m.0.cv1", "leaf", "backbone.stage5.1.m.0"),
    ("Backbone/stage5/c3k2.m.0.cv2", "backbone.stage5.1.m.0.cv2", "leaf", "backbone.stage5.1.m.0"),
    ("Backbone/stage5/c3k2.m.0.m.0 (Bottleneck)", "backbone.stage5.1.m.0.m.0", "subblock", "backbone.stage5.1.m.0"),
    ("Backbone/stage5/c3k2.m.0.m.1 (Bottleneck)", "backbone.stage5.1.m.0.m.1", "subblock", "backbone.stage5.1.m.0"),
    ("Backbone/stage5/c3k2.m.0.cv3", "backbone.stage5.1.m.0.cv3", "leaf", "backbone.stage5.1.m.0"),
    ("Backbone/stage5/c3k2.cv2", "backbone.stage5.1.cv2", "leaf", "backbone.stage5.1"),
    ("Backbone/stage5/sppf.cv1", "backbone.stage5.2.cv1", "leaf", "backbone.stage5.2"),
    ("Backbone/stage5/sppf.m (MaxPool5x5 x3)", "backbone.stage5.2.m", "leaf", "backbone.stage5.2"),
    ("Backbone/stage5/sppf.cv2", "backbone.stage5.2.cv2", "leaf", "backbone.stage5.2"),
)

STATIC_SUBMODULE_SPECS_AFTER_C2PSA: tuple[tuple[str, str, str, str], ...] = (
    # ---- Neck (PANet) ----
    ("Neck/reduce5", "neck.reduce5", "substage", "neck"),
    ("Neck/upsample (shared x2)", "neck.up", "substage", "neck"),
    ("Neck/c3k2_p4", "neck.c3k2_p4", "substage", "neck"),
    ("Neck/c3k2_p4.cv1", "neck.c3k2_p4.cv1", "leaf", "neck.c3k2_p4"),
    ("Neck/c3k2_p4.m.0 (Bottleneck)", "neck.c3k2_p4.m.0", "block", "neck.c3k2_p4"),
    ("Neck/c3k2_p4.cv2", "neck.c3k2_p4.cv2", "leaf", "neck.c3k2_p4"),
    ("Neck/reduce4", "neck.reduce4", "substage", "neck"),
    ("Neck/p2_lce (LocalContrast)", "neck.p2_lce", "substage", "neck"),
    ("Neck/p2_to_p3 (SPDConv)", "neck.p2_to_p3", "substage", "neck"),
    ("Neck/p2_to_p3.conv", "neck.p2_to_p3.conv", "leaf", "neck.p2_to_p3"),
    ("Neck/c3k2_p3", "neck.c3k2_p3", "substage", "neck"),
    ("Neck/c3k2_p3.cv1", "neck.c3k2_p3.cv1", "leaf", "neck.c3k2_p3"),
    ("Neck/c3k2_p3.m.0 (Bottleneck)", "neck.c3k2_p3.m.0", "block", "neck.c3k2_p3"),
    ("Neck/c3k2_p3.cv2", "neck.c3k2_p3.cv2", "leaf", "neck.c3k2_p3"),
    ("Neck/reduce3", "neck.reduce3", "substage", "neck"),
    ("Neck/p2_sem_gate (SemanticGate)", "neck.p2_sem_gate", "substage", "neck"),
    ("Neck/c3k2_p2", "neck.c3k2_p2", "substage", "neck"),
    ("Neck/c3k2_p2.cv1", "neck.c3k2_p2.cv1", "leaf", "neck.c3k2_p2"),
    ("Neck/c3k2_p2.m.0 (Bottleneck)", "neck.c3k2_p2.m.0", "block", "neck.c3k2_p2"),
    ("Neck/c3k2_p2.cv2", "neck.c3k2_p2.cv2", "leaf", "neck.c3k2_p2"),
    ("Neck/p2_sam (SAM)", "neck.p2_sam", "substage", "neck"),
    ("Neck/down2", "neck.down2", "substage", "neck"),
    ("Neck/c3k2_n3", "neck.c3k2_n3", "substage", "neck"),
    ("Neck/c3k2_n3.cv1", "neck.c3k2_n3.cv1", "leaf", "neck.c3k2_n3"),
    ("Neck/c3k2_n3.m.0 (Bottleneck)", "neck.c3k2_n3.m.0", "block", "neck.c3k2_n3"),
    ("Neck/c3k2_n3.cv2", "neck.c3k2_n3.cv2", "leaf", "neck.c3k2_n3"),
    ("Neck/down3", "neck.down3", "substage", "neck"),
    ("Neck/c3k2_n4", "neck.c3k2_n4", "substage", "neck"),
    ("Neck/c3k2_n4.cv1", "neck.c3k2_n4.cv1", "leaf", "neck.c3k2_n4"),
    ("Neck/c3k2_n4.m.0 (Bottleneck)", "neck.c3k2_n4.m.0", "block", "neck.c3k2_n4"),
    ("Neck/c3k2_n4.cv2", "neck.c3k2_n4.cv2", "leaf", "neck.c3k2_n4"),
    ("Neck/down4", "neck.down4", "substage", "neck"),
    ("Neck/c3k2_n5", "neck.c3k2_n5", "substage", "neck"),
    ("Neck/c3k2_n5.cv1", "neck.c3k2_n5.cv1", "leaf", "neck.c3k2_n5"),
    ("Neck/c3k2_n5.m.0 (Bottleneck)", "neck.c3k2_n5.m.0", "block", "neck.c3k2_n5"),
    ("Neck/c3k2_n5.cv2", "neck.c3k2_n5.cv2", "leaf", "neck.c3k2_n5"),
    # ---- Detect Head (Task-Aligned DFL) ----
    ("Detect/cv_share (Shared box+cls DW trunk)", "detect.cv_share", "substage", "detect"),
    ("Detect/cv2 (Box branch all scales)", "detect.cv2", "substage", "detect"),
    ("Detect/cv3 (Cls branch all scales)", "detect.cv3", "substage", "detect"),
    ("Detect/interact (TaskInteract)", "detect.interact", "substage", "detect"),
    ("Detect/dfl", "detect.dfl", "substage", "detect"),
)


def _detect_scale_labels(model: nn.Module, num_heads: int) -> list[str]:
    import math

    stride_buf = getattr(getattr(model, "detect", None), "stride", None)
    strides = (
        [int(round(float(s))) for s in stride_buf.tolist()]
        if stride_buf is not None and len(stride_buf) == num_heads
        else [8 * (2**i) for i in range(num_heads)]
    )
    labels: list[str] = []
    for idx, s in enumerate(strides):
        side = 640 // s if s > 0 else 0
        level = int(round(math.log2(s))) if s > 0 else idx + 3
        p_name = f"P{level}" if s > 0 and (1 << level) == s else f"H{idx}_s{s}"
        labels.append(f"{p_name} {side}x{side}")
    return labels


def _detect_branch_specs(model: nn.Module, modules: dict[str, nn.Module]) -> list[tuple[str, str, str, str]]:
    """Build Detect/cv2 and Detect/cv3 breakdown using actual head strides."""
    num_heads = len(getattr(getattr(model, "detect", None), "cv3", [])) or 3
    scale_labels = _detect_scale_labels(model, num_heads)
    specs: list[tuple[str, str, str, str]] = []
    for idx, scale in enumerate(scale_labels):
        b2 = f"detect.cv2.{idx}"
        if b2 in modules:
            specs.append((f"Detect/cv2.{idx} (Box {scale})", b2, "block", "detect.cv2"))
            for layer_idx in (0, 1):
                l_path = f"{b2}.{layer_idx}"
                if f"{l_path}.0" in modules and f"{l_path}.1" in modules:
                    specs.extend([
                        (f"Detect/cv2.{idx}.{layer_idx} (DW+PW)", l_path, "subblock", b2),
                        (f"Detect/cv2.{idx}.{layer_idx}.0 (DWConv3x3)", f"{l_path}.0", "leaf", l_path),
                        (f"Detect/cv2.{idx}.{layer_idx}.1 (PWConv1x1)", f"{l_path}.1", "leaf", l_path),
                    ])
                elif l_path in modules:
                    specs.append((f"Detect/cv2.{idx}.{layer_idx} (Conv3x3)", l_path, "leaf", b2))
            if f"{b2}.2" in modules:
                specs.append((f"Detect/cv2.{idx}.2 (Conv1x1)", f"{b2}.2", "leaf", b2))
    for idx, scale in enumerate(scale_labels):
        b_path = f"detect.cv3.{idx}"
        if b_path not in modules:
            continue
        specs.append((f"Detect/cv3.{idx} (Cls {scale})", b_path, "block", "detect.cv3"))
        for layer_idx in (0, 1):
            l_path = f"{b_path}.{layer_idx}"
            if f"{l_path}.0" in modules and f"{l_path}.1" in modules:
                leaf0_type = type(modules[f"{l_path}.0"]).__name__
                is_ms_ctx = leaf0_type == "MSContextDW"
                attn_type = type(modules[f"{l_path}.2"]).__name__ if f"{l_path}.2" in modules else None
                base_tag = "MSContext+PW" if is_ms_ctx else "DW+PW"
                block_tag = f"{base_tag}+{attn_type}" if attn_type else base_tag
                specs.extend([
                    (f"Detect/cv3.{idx}.{layer_idx} ({block_tag})", l_path, "subblock", b_path),
                    (f"Detect/cv3.{idx}.{layer_idx}.0 ({'MSContextDW' if is_ms_ctx else 'DWConv3x3'})", f"{l_path}.0", "leaf", l_path),
                    (f"Detect/cv3.{idx}.{layer_idx}.1 (PWConv1x1)", f"{l_path}.1", "leaf", l_path),
                ])
                if attn_type is not None:
                    specs.append((f"Detect/cv3.{idx}.{layer_idx}.2 ({attn_type})", f"{l_path}.2", "leaf", l_path))
            elif l_path in modules:
                specs.append((f"Detect/cv3.{idx}.{layer_idx} (Conv3x3)", l_path, "leaf", b_path))
        if f"{b_path}.2" in modules:
            specs.append((f"Detect/cv3.{idx}.2 (Conv1x1)", f"{b_path}.2", "leaf", b_path))
    for idx, scale in enumerate(scale_labels):
        i_path = f"detect.interact.{idx}"
        if i_path in modules:
            specs.append((f"Detect/interact.{idx} (TaskInteract {scale})", i_path, "block", "detect.interact"))
    return [item for item in specs if item[1] in modules]


def _resolve_target_specs(model: nn.Module, detail: str) -> tuple[tuple[str, str, str, str], ...]:
    modules = dict(model.named_modules())
    missing_coarse = [name for _, name, _, _ in COARSE_COST_MODULES if name not in modules]
    if missing_coarse:
        raise KeyError(f"模型结构缺少目标模块: {', '.join(missing_coarse)}")
    if detail == "coarse":
        return COARSE_COST_MODULES
    specs: list[tuple[str, str, str, str]] = list(COARSE_COST_MODULES)
    for label, mod_name, kind, parent in STATIC_SUBMODULE_SPECS_BEFORE_C2PSA:
        if mod_name in modules:
            if mod_name == "backbone.stage5.1.m.0":
                label = f"Backbone/stage5/c3k2.m.0 ({type(modules[mod_name]).__name__})"
            specs.append((label, mod_name, kind, parent))
    specs.extend(_c2psa_specs(modules))
    specs.extend(item for item in STATIC_SUBMODULE_SPECS_AFTER_C2PSA if item[1] in modules)
    specs.extend(_detect_branch_specs(model, modules))
    return tuple(specs)


def _maybe_adapt_legacy_c2psa(model: nn.Module, state_dict: dict[str, Any]) -> bool:
    """Swap PSABlock -> PSABlockLegacy when loading an older checkpoint."""
    is_legacy = any(".psa1.attention." in k or ".psa2.attention." in k for k in state_dict)
    if not is_legacy:
        return False
    c2psa = getattr(getattr(model, "backbone", None), "stage5", [None] * 4)[3]
    if c2psa is not None and hasattr(c2psa, "psa1") and hasattr(c2psa, "psa2"):
        c1 = c2psa.cv1.block[0].in_channels
        c2psa.psa1 = PSABlockLegacy(c1 // 2)
        c2psa.psa2 = PSABlockLegacy(c1 // 2)
    return True


class _MultiCallReplay(nn.Module):
    """Replay all captured forward calls of a module during one network pass."""

    def __init__(self, target: nn.Module, call_inputs: list[tuple[Any, ...]]) -> None:
        super().__init__()
        self.target = target
        self.call_inputs = call_inputs

    def forward(self) -> list[Any]:
        return [self.target(*inp) for inp in self.call_inputs]


def _format_shapes(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return "x".join(str(d) for d in obj.shape)
    if isinstance(obj, (tuple, list)):
        return [_format_shapes(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _format_shapes(v) for k, v in obj.items()}
    return type(obj).__name__


def _measure_cuda_graph_ms(
    callable_mod: nn.Module,
    inputs: tuple[Any, ...],
    *,
    device: torch.device,
    runs: int,
    warmup: int,
    iterations: int,
) -> dict[str, Any] | None:
    """Measure pure GPU kernel replay latency via CUDA Graph when supported."""
    if device.type != "cuda":
        return None
    # Detect._decode_for_nms -> make_anchors calls float(strides[i]) on a CUDA
    # buffer, which triggers a host-device sync and is forbidden during capture.
    if any(sub.__class__.__name__ == "Detect" for sub in callable_mod.modules()):
        return None
    try:
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.inference_mode():
            with torch.cuda.stream(s):
                for _ in range(max(warmup, 5)):
                    callable_mod(*inputs)
            torch.cuda.current_stream(device).wait_stream(s)
            torch.cuda.synchronize(device)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=s):
                callable_mod(*inputs)
            torch.cuda.synchronize(device)

            run_times: list[float] = []
            for _ in range(runs):
                for _ in range(max(warmup, 3)):
                    graph.replay()
                torch.cuda.synchronize(device)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(iterations):
                    graph.replay()
                end.record()
                end.synchronize()
                run_times.append(float(start.elapsed_time(end) / iterations))
        return {
            "graph_latency_runs_ms": run_times,
            "graph_latency_mean_ms": statistics.fmean(run_times),
            "graph_latency_std_ms": statistics.stdev(run_times) if len(run_times) > 1 else 0.0,
        }
    except Exception:
        torch.cuda.current_stream(device)
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="包含 config.yaml 和 checkpoints/ 的训练 run")
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--image-size", type=int, default=None, help="默认采用该 run 的 dataset.image_size")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default=None, help="默认优先 CUDA，否则 CPU")
    parser.add_argument("--runs", type=int, default=3, help="独立计时轮数，默认 3")
    parser.add_argument("--warmup", type=int, default=3, help="每轮预热次数")
    parser.add_argument("--iterations", type=int, default=10, help="每轮计时前向次数")
    parser.add_argument(
        "--detail",
        choices=("coarse", "full"),
        default="full",
        help="coarse 仅输出顶层、stage 与 stage5_block；full 进一步拆解 stage2-5/SPPF/C2PSA/Neck/Detect 子模块",
    )
    parser.add_argument(
        "--no-cuda-graph",
        action="store_true",
        help="关闭额外的 CUDA Graph 纯 GPU 核耗时测量",
    )
    parser.add_argument(
        "--no-fuse",
        action="store_true",
        help="关闭 RepConv 部署期重参数化融合（默认分析融合后推理耗时）",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def _load_config(path: Path) -> dict[str, Any]:
    import yaml

    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"配置格式错误: {path}")
    return config


def _resolve_device(requested: str | None) -> torch.device:
    if requested:
        if requested.startswith("cuda") and not torch.cuda.is_available():
            print(f"[warn] CUDA 不可用，使用 CPU 代替 {requested}")
            return torch.device("cpu")
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _capture_invocations(
    model: nn.Module,
    image: torch.Tensor,
    target_specs: tuple[tuple[str, str, str, str], ...],
) -> tuple[dict[str, list[tuple[Any, ...]]], dict[str, list[Any]]]:
    modules = dict(model.named_modules())
    captured_inputs: dict[str, list[tuple[Any, ...]]] = {name: [] for _, name, _, _ in target_specs}
    captured_out_shapes: dict[str, list[Any]] = {name: [] for _, name, _, _ in target_specs}
    handles = []
    for _, name, _, _ in target_specs:
        def save_io(_module: nn.Module, inputs: tuple[Any, ...], output: Any, module_name: str = name) -> None:
            captured_inputs[module_name].append(inputs)
            captured_out_shapes[module_name].append(_format_shapes(output))

        handles.append(modules[name].register_forward_hook(save_io))
    try:
        with torch.inference_mode():
            model(image)
    finally:
        for handle in handles:
            handle.remove()
    return captured_inputs, captured_out_shapes


def analyze(args: argparse.Namespace) -> Path:
    run_dir = args.run_dir.expanduser().resolve()
    config_path = run_dir / "config.yaml"
    checkpoint_path = run_dir / "checkpoints" / f"{args.checkpoint}.pth"
    if not config_path.is_file():
        raise FileNotFoundError(f"run 配置不存在: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {checkpoint_path}")
    if args.batch_size <= 0 or args.runs <= 0 or args.warmup < 0 or args.iterations <= 0:
        raise ValueError("batch-size/runs/iterations 必须为正数，warmup 不能为负数")

    cfg = _load_config(config_path)
    device = _resolve_device(args.device)
    image_size = int(args.image_size or cfg["dataset"]["image_size"])
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(cfg, int(state.get("nc", cfg.get("dataset", {}).get("nc", 80))))
    used_legacy_c2psa = _maybe_adapt_legacy_c2psa(model, state["model"])
    model.load_state_dict(state["model"])
    from src.models.detection.YOLO.yolo11_common import RepConv, fuse_repconv

    has_repconv = any(isinstance(m, RepConv) or callable(getattr(m, "switch_to_deploy", None)) for m in model.modules())
    repconv_fused = False
    if has_repconv and not bool(getattr(args, "no_fuse", False)):
        fuse_repconv(model)
        repconv_fused = True
    model.to(device).eval()

    detail = getattr(args, "detail", "full")
    no_cuda_graph = bool(getattr(args, "no_cuda_graph", False))
    target_specs = _resolve_target_specs(model, detail)

    image = torch.zeros(args.batch_size, 3, image_size, image_size, device=device)
    captured_inputs, captured_out_shapes = _capture_invocations(model, image, target_specs)
    modules = dict(model.named_modules())

    total_model_params = count_parameters(model)["total"]
    results: list[dict[str, Any]] = []
    root_flops = 0
    for label, module_name, kind, parent_name in target_specs:
        print(f"分析模块: {label}")
        mod = modules[module_name]
        call_list = captured_inputs[module_name]
        calls_per_forward = len(call_list)

        if calls_per_forward == 0:
            child_mods_and_inputs = [
                (modules[sub_name], captured_inputs[sub_name])
                for _, sub_name, _, sub_parent in target_specs
                if sub_parent == module_name and len(captured_inputs[sub_name]) > 0
            ]
            if isinstance(mod, (nn.ModuleList, nn.Sequential)) and child_mods_and_inputs:
                class _ModuleListReplay(nn.Module):
                    def __init__(self, target_ml: nn.Module, items: list[tuple[nn.Module, list[tuple[Any, ...]]]]) -> None:
                        super().__init__()
                        self.target_ml = target_ml
                        self.items = items

                    def forward(self) -> list[Any]:
                        out = []
                        for child_m, child_inps in self.items:
                            for inp in child_inps:
                                out.append(child_m(*inp))
                        return out

                replay_ml = _ModuleListReplay(mod, child_mods_and_inputs)
                cost = measure_module_cost(
                    replay_ml,
                    (),
                    runs=args.runs,
                    warmup=args.warmup,
                    iterations=args.iterations,
                    device=device,
                )
                graph_cost = (
                    None
                    if no_cuda_graph
                    else _measure_cuda_graph_ms(
                        replay_ml, (), device=device, runs=args.runs, warmup=args.warmup, iterations=args.iterations
                    )
                )
                in_shape_desc = [_format_shapes(inp) for _, inps in child_mods_and_inputs for inp in inps]
                out_shape_desc = [
                    captured_out_shapes[sub_name]
                    for _, sub_name, _, sub_parent in target_specs
                    if sub_parent == module_name and len(captured_inputs[sub_name]) > 0
                ]
                calls_per_forward = 1
            else:
                params = count_parameters(mod)
                cost = {
                    "parameters_total": params["total"],
                    "parameters_trainable": params["trainable"],
                    "estimated_flops_per_forward": 0,
                    "latency_runs_ms": [0.0] * args.runs,
                    "latency_mean_ms": 0.0,
                    "latency_std_ms": 0.0,
                }
                graph_cost = {
                    "graph_latency_runs_ms": [0.0] * args.runs,
                    "graph_latency_mean_ms": 0.0,
                    "graph_latency_std_ms": 0.0,
                } if (device.type == "cuda" and not no_cuda_graph) else None
                in_shape_desc = []
                out_shape_desc = []
        elif calls_per_forward == 1:
            cost = measure_module_cost(
                mod,
                call_list[0],
                runs=args.runs,
                warmup=args.warmup,
                iterations=args.iterations,
                device=device,
            )
            graph_cost = (
                None
                if no_cuda_graph
                else _measure_cuda_graph_ms(
                    mod, call_list[0], device=device, runs=args.runs, warmup=args.warmup, iterations=args.iterations
                )
            )
            in_shape_desc = _format_shapes(call_list[0])
            out_shape_desc = captured_out_shapes[module_name][0]
        else:
            replay = _MultiCallReplay(mod, call_list)
            cost = measure_module_cost(
                replay,
                (),
                runs=args.runs,
                warmup=args.warmup,
                iterations=args.iterations,
                device=device,
            )
            graph_cost = (
                None
                if no_cuda_graph
                else _measure_cuda_graph_ms(
                    replay, (), device=device, runs=args.runs, warmup=args.warmup, iterations=args.iterations
                )
            )
            in_shape_desc = [_format_shapes(inp) for inp in call_list]
            out_shape_desc = captured_out_shapes[module_name]

        if module_name == "":
            root_flops = int(cost["estimated_flops_per_forward"])

        row: dict[str, Any] = {
            "label": label,
            "module": module_name or "<root>",
            "parent": parent_name or ("<none>" if module_name == "" else "<root>"),
            "type": type(mod).__name__,
            "kind": kind,
            "calls_per_forward": calls_per_forward,
            "input_shapes": in_shape_desc,
            "output_shapes": out_shape_desc,
            "parameters_total": cost["parameters_total"],
            "parameters_trainable": cost["parameters_trainable"],
            "parameters_pct": round(100.0 * cost["parameters_total"] / total_model_params, 4) if total_model_params else 0.0,
            "estimated_flops_per_forward": cost["estimated_flops_per_forward"],
            "flops_pct": round(100.0 * cost["estimated_flops_per_forward"] / root_flops, 4) if root_flops else 0.0,
            "latency_mean_ms": cost["latency_mean_ms"],
            "latency_std_ms": cost["latency_std_ms"],
            "latency_runs_ms": cost["latency_runs_ms"],
            "graph_latency_mean_ms": graph_cost["graph_latency_mean_ms"] if graph_cost else None,
            "graph_latency_std_ms": graph_cost["graph_latency_std_ms"] if graph_cost else None,
            "graph_latency_runs_ms": graph_cost["graph_latency_runs_ms"] if graph_cost else None,
        }
        results.append(row)

    out_dir = args.output_dir or (
        run_dir / "module_cost" / f"{args.checkpoint}_img{image_size}_b{args.batch_size}"
    )
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = (
        "label",
        "module",
        "parent",
        "type",
        "kind",
        "calls_per_forward",
        "input_shapes",
        "output_shapes",
        "parameters_total",
        "parameters_trainable",
        "parameters_pct",
        "estimated_flops_per_forward",
        "flops_pct",
        "latency_mean_ms",
        "latency_std_ms",
        "latency_runs_ms",
        "graph_latency_mean_ms",
        "graph_latency_std_ms",
        "graph_latency_runs_ms",
    )
    json_cols = {"input_shapes", "output_shapes", "latency_runs_ms", "graph_latency_runs_ms"}
    with (out_dir / "module_cost.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow(
                {
                    key: (json.dumps(row[key], ensure_ascii=False) if key in json_cols else row[key])
                    for key in fields
                }
            )

    summary = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "model": cfg.get("model", {}).get("display_name"),
        "c2psa_variant": "legacy" if used_legacy_c2psa else "current",
        "repconv_fused": repconv_fused,
        "detail": detail,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "input_shape": list(image.shape),
        "independent_runs": args.runs,
        "warmup_iterations": args.warmup,
        "timed_iterations_per_run": args.iterations,
        "flops_note": (
            "PyTorch Profiler estimate across actual forward invocations; "
            "modules invoked multiple times (e.g., SPPF MaxPool x3, Neck.reduce4 x2, Neck.up x2) "
            "reflect total cost per network forward; uninvoked modules report calls_per_forward=0."
        ),
        "parameter_note": (
            "Parent rows (Full Model, Backbone, Neck, Detect Head, stage*, C3k2, SPPF, C2PSA, PSABlock) "
            "include their child modules and Backbone/stage5 includes its stage5_block rows; "
            "do not sum parent and child rows."
        ),
        "modules": results,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"复杂度报告: {out_dir}")
    return out_dir


def analyze_run(
    run_dir: Path,
    *,
    device: torch.device | str | None = None,
    checkpoint: str = "best",
    image_size: int | None = None,
    batch_size: int = 1,
    runs: int = 3,
    warmup: int = 3,
    iterations: int = 10,
    detail: str = "full",
    no_cuda_graph: bool = False,
    no_fuse: bool = False,
) -> Path:
    """Convenience entry point used by ``train.py``."""
    return analyze(argparse.Namespace(
        run_dir=Path(run_dir),
        checkpoint=checkpoint,
        image_size=image_size,
        batch_size=batch_size,
        device=str(device) if device is not None else None,
        runs=runs,
        warmup=warmup,
        iterations=iterations,
        detail=detail,
        no_cuda_graph=no_cuda_graph,
        no_fuse=no_fuse,
        output_dir=None,
    ))


def main() -> None:
    analyze(parse_args())


if __name__ == "__main__":
    main()
