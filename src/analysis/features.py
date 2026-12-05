"""Small tensor metrics for activation and representation analysis."""

from __future__ import annotations

import torch


def _activation_tensor(activation: torch.Tensor) -> torch.Tensor:
    if not isinstance(activation, torch.Tensor):
        raise TypeError("activation 必须是 torch.Tensor")
    if activation.ndim < 2:
        raise ValueError("activation 需至少为 [N, C]")
    if activation.numel() == 0:
        raise ValueError("activation 不能为空")
    return activation.detach().float()


def channel_statistics(activation: torch.Tensor, *, eps: float = 1e-8) -> dict[str, torch.Tensor]:
    """Summarize each channel of ``[N, C, ...]`` activations.

    Returns CPU vectors for mean, standard deviation, RMS, and active fraction.
    Active fraction is the proportion of values whose absolute magnitude exceeds
    ``eps``; it is a simple dead-channel indicator, not a model-quality score.
    """
    value = _activation_tensor(activation)
    dims = (0, *range(2, value.ndim))
    return {
        "mean": value.mean(dim=dims).cpu(),
        "std": value.std(dim=dims, unbiased=False).cpu(),
        "rms": value.square().mean(dim=dims).sqrt().cpu(),
        "active_fraction": value.abs().gt(eps).float().mean(dim=dims).cpu(),
    }


def channel_similarity(
    activation: torch.Tensor,
    *,
    method: str = "pearson",
    max_observations: int | None = 100_000,
) -> torch.Tensor:
    """Return a ``[C, C]`` channel similarity matrix for ``[N, C, ...]``.

    Batch and spatial positions form observations. Pearson centers each channel;
    cosine keeps the original mean and measures vector direction. ``max_observations``
    deterministically subsamples flattened observations to cap memory use. A
    constant channel has zero similarity because its normalized vector is zero.
    """
    value = _activation_tensor(activation)
    method = method.lower()
    if method not in {"pearson", "cosine"}:
        raise ValueError("method 只支持 'pearson' 或 'cosine'")

    matrix = value.movedim(1, 0).reshape(value.shape[1], -1)
    if max_observations is not None:
        if max_observations <= 0:
            raise ValueError("max_observations 必须为正数或 None")
        if matrix.shape[1] > max_observations:
            indices = torch.linspace(
                0, matrix.shape[1] - 1, max_observations, device=matrix.device
            ).long()
            matrix = matrix[:, indices]
    if method == "pearson":
        matrix = matrix - matrix.mean(dim=1, keepdim=True)
    matrix = torch.nn.functional.normalize(matrix, p=2, dim=1, eps=1e-12)
    return (matrix @ matrix.T).clamp(-1.0, 1.0).cpu()


def pooled_features(activation: torch.Tensor) -> torch.Tensor:
    """Convert ``[N, C, ...]`` activations to one feature row per sample.

    Spatial/other trailing dimensions are averaged independently per sample.
    The returned ``[N, C]`` matrix is useful for comparing layers with CKA.
    """
    value = _activation_tensor(activation)
    if value.ndim == 2:
        return value
    return value.flatten(start_dim=2).mean(dim=-1)


def linear_cka(x: torch.Tensor, y: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Compute linear CKA for two ``[samples, features]`` representations.

    Inputs must contain the same samples in the same order. The calculation uses
    sample Gram matrices, so feature widths may differ.
    """
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("linear_cka 输入必须为 [samples, features]")
    if x.shape[0] != y.shape[0]:
        raise ValueError("linear_cka 两个输入的样本数必须相同且顺序对应")
    if x.shape[0] < 2:
        raise ValueError("linear_cka 至少需要两个样本")
    x = x.detach().float()
    y = y.detach().to(device=x.device, dtype=torch.float32)
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    gram_x = x @ x.T
    gram_y = y @ y.T
    numerator = (gram_x * gram_y).sum()
    denominator = torch.linalg.vector_norm(gram_x) * torch.linalg.vector_norm(gram_y)
    return (numerator / denominator.clamp_min(eps)).clamp(0.0, 1.0).cpu()
