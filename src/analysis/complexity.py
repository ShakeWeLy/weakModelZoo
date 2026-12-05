"""Reusable parameter, FLOPs-estimate, and latency measurements for modules."""

from __future__ import annotations

import statistics
import time
from typing import Any

import torch
from torch import nn


def count_parameters(module: nn.Module) -> dict[str, int]:
    """Return exact total and trainable parameter counts for a module."""
    parameters = list(module.parameters())
    return {
        "total": sum(parameter.numel() for parameter in parameters),
        "trainable": sum(parameter.numel() for parameter in parameters if parameter.requires_grad),
    }


def _estimate_flops(module: nn.Module, inputs: tuple[Any, ...], device: torch.device) -> int:
    """Use PyTorch Profiler's operator FLOPs estimates for one forward pass."""
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.inference_mode(), torch.profiler.profile(activities=activities, with_flops=True) as prof:
        module(*inputs)
    return int(sum(float(getattr(event, "flops", 0) or 0) for event in prof.key_averages()))


def _measure_once(
    module: nn.Module,
    inputs: tuple[Any, ...],
    *,
    device: torch.device,
    warmup: int,
    iterations: int,
) -> float:
    with torch.inference_mode():
        for _ in range(warmup):
            module(*inputs)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                module(*inputs)
            end.record()
            end.synchronize()
            return float(start.elapsed_time(end) / iterations)

        start_time = time.perf_counter()
        for _ in range(iterations):
            module(*inputs)
        return (time.perf_counter() - start_time) * 1000.0 / iterations


def measure_module_cost(
    module: nn.Module,
    inputs: tuple[Any, ...],
    *,
    runs: int = 3,
    warmup: int = 3,
    iterations: int = 10,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Measure one module with repeated independent timing sessions.

    ``inputs`` are positional arguments for ``module(*inputs)``. FLOPs are
    PyTorch Profiler estimates (some operators may not be counted); parameter
    counts are exact. Latency runs are separate warmup + timed sessions.
    """
    if runs <= 0 or warmup < 0 or iterations <= 0:
        raise ValueError("runs/iterations 必须为正数，warmup 不能为负数")
    if not isinstance(inputs, tuple):
        raise TypeError("inputs 必须是 positional arguments tuple，例如 (tensor,) 或 (p3, p4, p5)")
    resolved_device = torch.device(device) if device is not None else next(
        (parameter.device for parameter in module.parameters()), torch.device("cpu")
    )
    training_states = {submodule: submodule.training for submodule in module.modules()}
    module.eval()
    try:
        flops = _estimate_flops(module, inputs, resolved_device)
        per_run_ms = [
            _measure_once(
                module, inputs, device=resolved_device, warmup=warmup, iterations=iterations
            )
            for _ in range(runs)
        ]
    finally:
        for submodule, was_training in training_states.items():
            submodule.training = was_training

    params = count_parameters(module)
    return {
        "parameters_total": params["total"],
        "parameters_trainable": params["trainable"],
        "estimated_flops_per_forward": flops,
        "latency_runs_ms": per_run_ms,
        "latency_mean_ms": statistics.fmean(per_run_ms),
        "latency_std_ms": statistics.stdev(per_run_ms) if len(per_run_ms) > 1 else 0.0,
        "runs": runs,
        "warmup_iterations": warmup,
        "timed_iterations_per_run": iterations,
    }
