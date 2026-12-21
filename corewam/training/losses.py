from __future__ import annotations

import torch


def predicted_clean(
    noisy: torch.Tensor,
    velocity: torch.Tensor,
    sigma: torch.Tensor | float,
) -> torch.Tensor:
    """Flow-matching clean estimate x_0 = x_sigma - sigma * v."""
    return noisy - _broadcast_sigma(sigma, noisy) * velocity


def renoise(
    clean: torch.Tensor,
    sigma: torch.Tensor | float,
    noise: torch.Tensor,
) -> torch.Tensor:
    sigma_view = _broadcast_sigma(sigma, clean)
    return (1.0 - sigma_view) * clean + sigma_view * noise


def flow_target(noisy: torch.Tensor, clean: torch.Tensor, sigma) -> torch.Tensor:
    """Velocity that maps a perturbed sample to the paired clean sample."""
    sigma_view = _broadcast_sigma(sigma, noisy)
    if torch.any(sigma_view <= 0):
        raise ValueError("Flow target requires sigma > 0")
    return (noisy - clean) / sigma_view


def masked_flow_matching_loss(
    predicted_velocity: torch.Tensor,
    noisy: torch.Tensor,
    clean: torch.Tensor,
    sigma: torch.Tensor | float,
    mask: torch.Tensor,
) -> torch.Tensor:
    if predicted_velocity.shape != noisy.shape or noisy.shape != clean.shape:
        raise ValueError("Predicted, noisy, and clean action tensors must match")
    if mask.shape != clean.shape:
        raise ValueError("Action mask must have the same shape as the action")

    target = flow_target(noisy, clean, sigma).float()
    error = (predicted_velocity.float() - target) * mask.float()
    valid = mask.float().flatten(1).sum(dim=1).clamp_min(1.0)
    per_sample = error.square().flatten(1).sum(dim=1) / valid
    return per_sample.mean()


def dmd_gradient(
    fake_clean: torch.Tensor,
    real_clean: torch.Tensor,
    generated_clean: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Return the mean-normalized DMD pseudo-gradient."""

    numerator = fake_clean.float() - real_clean.float()
    reference_error = generated_clean.float() - real_clean.float()
    if mask is not None:
        numerator = numerator * mask.float()
        reference_error = reference_error * mask.float()
    if mask is None:
        denominator = reference_error.abs().flatten(1).mean(dim=1)
    else:
        valid = mask.float().flatten(1).sum(dim=1).clamp_min(1.0)
        denominator = reference_error.abs().flatten(1).sum(dim=1) / valid
    denominator = denominator.clamp_min(eps)
    denominator = denominator.view(denominator.shape[0], *([1] * (numerator.ndim - 1)))
    return numerator / denominator


def surrogate_loss(
    generated_clean: torch.Tensor,
    gradient: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pseudo-loss whose derivative with respect to G is the supplied gradient."""
    generated_fp32 = generated_clean.float()
    target = (generated_fp32 - gradient.float()).detach()
    residual = generated_fp32 - target
    if mask is None:
        return 0.5 * residual.square().flatten(1).mean(dim=1).mean()

    residual = residual * mask
    valid = mask.flatten(1).sum(dim=1).clamp_min(1.0)
    return 0.5 * (residual.square().flatten(1).sum(dim=1) / valid).mean()


def gradient_injection_loss(
    value: torch.Tensor, gradient: torch.Tensor
) -> torch.Tensor:
    """Zero-valued scalar whose derivative w.r.t. ``value`` is ``gradient``."""
    if value.shape != gradient.shape:
        raise ValueError("Injected gradient must have the value tensor's shape")
    value_fp32 = value.float()
    return ((value_fp32 - value_fp32.detach()) * gradient.detach().float()).sum()


def calibrate_action_vjp(
    action_vjp: torch.Tensor,
    video_dmd_gradient: torch.Tensor,
    *,
    max_rescale: float = 100.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Calibrate the action-to-video VJP against the video DM gradient per sample."""
    if action_vjp.shape != video_dmd_gradient.shape:
        raise ValueError("Action VJP and video DM gradient must have the same shape")
    if action_vjp.ndim < 2:
        raise ValueError("Action VJP needs batch and feature axes")
    if max_rescale <= 0 or eps <= 0:
        raise ValueError("max_rescale and eps must be positive")

    vjp = action_vjp.detach().float()
    video = video_dmd_gradient.detach().float()
    actual_video = video / float(video.shape[0] * video[0].numel())
    vjp_rms = vjp.flatten(1).square().mean(dim=1).sqrt()
    video_rms = actual_video.flatten(1).square().mean(dim=1).sqrt()
    gamma = (video_rms / vjp_rms.clamp_min(eps)).clamp(max=max_rescale)
    view = (gamma.shape[0],) + (1,) * (vjp.ndim - 1)
    calibrated_vjp = vjp * gamma.view(view)
    return calibrated_vjp.detach()


def critic_timestep_weight(
    sigma: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("Critic timestep temperature must be positive")
    return torch.exp(-2.0 * ((sigma - 0.5) / temperature).square())


def _broadcast_sigma(
    sigma: torch.Tensor | float,
    reference: torch.Tensor,
) -> torch.Tensor:
    sigma_tensor = torch.as_tensor(
        sigma, device=reference.device, dtype=reference.dtype
    )
    if sigma_tensor.ndim == 0:
        return sigma_tensor
    if sigma_tensor.ndim == 1:
        if sigma_tensor.shape[0] != reference.shape[0]:
            raise ValueError("A 1-D sigma tensor must have one value per sample")
        return sigma_tensor.view(sigma_tensor.shape[0], *([1] * (reference.ndim - 1)))
    if sigma_tensor.ndim == 2:
        if sigma_tensor.shape != (reference.shape[0], reference.shape[2]):
            raise ValueError("A 2-D sigma tensor must have shape [batch, frames]")
        shape = [reference.shape[0], 1, reference.shape[2]]
        shape.extend([1] * (reference.ndim - 3))
        return sigma_tensor.view(*shape)
    raise ValueError("sigma must be scalar, [batch], or [batch, frames]")
