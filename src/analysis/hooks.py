"""Forward-hook utilities for collecting intermediate model activations."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import nn


Selector = str | int | Callable[[Any], Any] | None


def _select_tensor(output: Any, selector: Selector, layer_name: str) -> torch.Tensor:
    if callable(selector):
        output = selector(output)
    elif isinstance(selector, str):
        if not isinstance(output, Mapping):
            raise TypeError(f"{layer_name}: 字符串 selector 需要 mapping 输出")
        output = output[selector]
    elif isinstance(selector, int):
        if not isinstance(output, (tuple, list)):
            raise TypeError(f"{layer_name}: 整数 selector 需要 tuple/list 输出")
        output = output[selector]

    if not isinstance(output, torch.Tensor):
        raise TypeError(
            f"{layer_name}: hook 输出需选择为 Tensor，实际为 {type(output).__name__}"
        )
    return output


class ActivationCollector:
    """Collect detached outputs from selected named modules during forward passes.

    Args:
        model: Model whose ``named_modules()`` are searched.
        layers: Module names, or a mapping from module name to output selector.
            Selectors may be a mapping key, tuple/list index, callable, or None
            when the module directly returns a tensor.
        to_cpu: Move captured tensors to CPU to avoid retaining GPU memory.
        clone: Clone the detached tensor, useful when later layers mutate views.

    The collector is a context manager so hook handles are always removed. Each
    layer stores a list, one entry per invocation; call ``clear()`` between
    batches if only the latest forward is needed.

    Example::

        with ActivationCollector(model, {"backbone": 0, "neck": 1}) as capture:
            model(images)
        p3 = capture.outputs["backbone"][0]
    """

    def __init__(
        self,
        model: nn.Module,
        layers: Sequence[str] | Mapping[str, Selector],
        *,
        to_cpu: bool = True,
        clone: bool = False,
    ) -> None:
        self.model = model
        if isinstance(layers, str):
            self.selectors = {layers: None}
        elif isinstance(layers, Mapping):
            self.selectors = dict(layers)
        else:
            self.selectors = {name: None for name in layers}
        self.to_cpu = to_cpu
        self.clone = clone
        self.outputs: dict[str, list[torch.Tensor]] = {name: [] for name in self.selectors}
        self._handles: list[Any] = []

    def __enter__(self) -> ActivationCollector:
        modules = dict(self.model.named_modules())
        missing = [name for name in self.selectors if name not in modules]
        if missing:
            raise KeyError(f"模型中找不到模块: {', '.join(missing)}")
        try:
            for name, selector in self.selectors.items():
                self._handles.append(
                    modules[name].register_forward_hook(self._make_hook(name, selector))
                )
        except Exception:
            self.close()
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def _make_hook(self, name: str, selector: Selector):
        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            value = _select_tensor(output, selector, name).detach()
            if self.to_cpu:
                value = value.cpu()
            if self.clone:
                value = value.clone()
            self.outputs[name].append(value)

        return hook

    def clear(self) -> None:
        """Discard captured tensors while keeping hooks registered."""
        for values in self.outputs.values():
            values.clear()

    def close(self) -> None:
        """Remove all registered hooks; safe to call more than once."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
