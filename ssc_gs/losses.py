from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ssc_gs.bootstrap import bootstrap_workspace

bootstrap_workspace()

from models.common.model.layers import ssim


@dataclass
class LossConfig:
    ssim_lambda: float = 0.2  # weight on SSIM term (matches common practice)
    sem_lambda: float = 1.0
    ignore_index: int = 255
    # Stabilize semantic optimization when learning per-Gaussian logits.
    # Large-magnitude logits can make softmax output exactly 0/1 in float32,
    # killing gradients (observed in practice).
    sem_temperature: float = 1.0
    sem_logit_clip: float = 20.0


def photo_l1_ssim(pred_rgb: torch.Tensor, gt_rgb: torch.Tensor, *, ssim_lambda: float) -> torch.Tensor:
    """Photometric loss: (1-λ)*L1 + λ*SSIM.

    Args:
        pred_rgb, gt_rgb: (B,3,H,W) in [0,1]
    """
    l1 = torch.mean(torch.abs(pred_rgb - gt_rgb))
    # ssim() returns per-pixel 1-SSIM like residual (see S4C implementation)
    ssim_res = torch.mean(ssim(pred_rgb, gt_rgb, pad_reflection=False, gaussian_average=True, comp_mode=True))
    return (1.0 - ssim_lambda) * l1 + ssim_lambda * ssim_res


def semantic_ce(
    pred_logits: torch.Tensor,
    target: torch.Tensor,
    *,
    ignore_index: int,
) -> torch.Tensor:
    """Cross entropy for semantic completion supervision.

    Args:
        pred_logits: (B,C,H,W)
        target: (B,H,W) long
    """
    return F.cross_entropy(pred_logits, target, ignore_index=ignore_index)


def semantic_nll_from_probs(
    pred_probs: torch.Tensor,
    target: torch.Tensor,
    *,
    ignore_index: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Negative log-likelihood using probabilities instead of logits.

    This is useful when the rendering step is a linear blend (e.g., splatting):
    rasterize per-Gaussian class probabilities, renormalize per-pixel, then apply NLL.

    Args:
        pred_probs: (B,C,H,W) probabilities (should sum to 1 along C).
        target: (B,H,W) long.
    """
    if pred_probs.dim() != 4:
        raise ValueError(f"Expected pred_probs (B,C,H,W), got {tuple(pred_probs.shape)}")
    if target.dim() != 3:
        raise ValueError(f"Expected target (B,H,W), got {tuple(target.shape)}")
    if pred_probs.shape[0] != target.shape[0] or pred_probs.shape[2:] != target.shape[1:]:
        raise ValueError("Shape mismatch between pred_probs and target")

    C = int(pred_probs.shape[1])
    valid = (target != ignore_index) & (target >= 0) & (target < C)
    if valid.sum() == 0:
        return torch.tensor(0.0, device=pred_probs.device, dtype=pred_probs.dtype)

    # Gather p(target) per pixel
    tgt = target.clone()
    tgt[~valid] = 0
    tgt = tgt.unsqueeze(1)  # (B,1,H,W)
    p = pred_probs.gather(1, tgt).squeeze(1)  # (B,H,W)
    # Use (p + eps) instead of clamp to keep gradients when p==0.
    nll = -torch.log((p.clamp(min=0.0)) + eps)
    return nll[valid].mean()


def depth_smoothness(
    pred_depth: torch.Tensor,
    img_01: torch.Tensor,
    *,
    downsample_to_pred: bool = True,
) -> torch.Tensor:
    """Edge-aware smoothness for predicted depth.

    This matches the intent of the report's "smoothness" term: encourage piecewise-smooth
    geometry while preserving depth discontinuities aligned with image edges.

    Args:
      pred_depth: (B,1,h,w) depth in meters (or any positive scale)
      img_01: (B,3,H,W) RGB in [0,1]
    """
    if pred_depth.dim() != 4 or pred_depth.shape[1] != 1:
        raise ValueError(f"Expected pred_depth (B,1,h,w), got {tuple(pred_depth.shape)}")
    if img_01.dim() != 4 or img_01.shape[1] != 3:
        raise ValueError(f"Expected img_01 (B,3,H,W), got {tuple(img_01.shape)}")

    if downsample_to_pred and img_01.shape[-2:] != pred_depth.shape[-2:]:
        img = F.interpolate(img_01, size=pred_depth.shape[-2:], mode="bilinear", align_corners=False)
    else:
        img = img_01

    # Normalize depth scale for stable gradients.
    depth = pred_depth / (pred_depth.mean(dim=(2, 3), keepdim=True).clamp(min=1e-3))

    def grad_x(t: torch.Tensor) -> torch.Tensor:
        return t[:, :, :, 1:] - t[:, :, :, :-1]

    def grad_y(t: torch.Tensor) -> torch.Tensor:
        return t[:, :, 1:, :] - t[:, :, :-1, :]

    d_dx = grad_x(depth).abs()
    d_dy = grad_y(depth).abs()

    i_dx = grad_x(img).abs().mean(dim=1, keepdim=True)
    i_dy = grad_y(img).abs().mean(dim=1, keepdim=True)

    w_dx = torch.exp(-i_dx)
    w_dy = torch.exp(-i_dy)

    return (d_dx * w_dx).mean() + (d_dy * w_dy).mean()


def free_space_loss_depth_based(
    rendered_depth: torch.Tensor,
    rendered_alpha: torch.Tensor,
    *,
    mask: Optional[torch.Tensor] = None,
    depth_bins: Optional[torch.Tensor] = None,
    num_samples: int = 64,
    depth_min: float = 1.0,
    depth_max: float = 72.0,
) -> torch.Tensor:
    """Free-space loss: penalize opacity in front of rendered surface.

    This is the core geometric constraint for occupancy learning in self-supervised SSC.
    For each pixel, we sample points along the ray from near to the rendered depth,
    and penalize high opacity at those "free-space" locations.

    Implementation follows S4C/NeRF convention:
      - For each ray, rendered_depth D̂ defines the expected surface location
      - All points t < D̂ should be transparent (low opacity)
      - Loss = mean(alpha(t) * indicator(t < D̂))

    Args:
        rendered_depth: (B,H,W,1) or (B,1,H,W) expected depth from rendering
        rendered_alpha: (B,H,W,1) or (B,1,H,W) accumulated alpha (transmittance)
        mask: (B,H,W) or (B,1,H,W) optional mask (e.g., exclude dynamic objects)
        depth_bins: (N,) optional pre-defined depth sampling bins
        num_samples: number of depth samples along each ray (if depth_bins not provided)
        depth_min, depth_max: depth range for sampling

    Returns:
        scalar loss value

    Note:
        This is a simplified version using rendered depth. A more accurate version
        would use per-sample transmittance T(t) from the rasterizer, but that requires
        modifying gsplat to return intermediate values. This depth-based version is
        sufficient for initial convergence.
    """
    # Normalize input shapes to (B,H,W,1)
    if rendered_depth.dim() == 4 and rendered_depth.shape[1] == 1:
        rendered_depth = rendered_depth.permute(0, 2, 3, 1)  # (B,1,H,W) -> (B,H,W,1)
    if rendered_alpha.dim() == 4 and rendered_alpha.shape[1] == 1:
        rendered_alpha = rendered_alpha.permute(0, 2, 3, 1)  # (B,1,H,W) -> (B,H,W,1)

    if rendered_depth.dim() != 4 or rendered_depth.shape[-1] != 1:
        raise ValueError(f"Expected rendered_depth (B,H,W,1), got {tuple(rendered_depth.shape)}")
    if rendered_alpha.dim() != 4 or rendered_alpha.shape[-1] != 1:
        raise ValueError(f"Expected rendered_alpha (B,H,W,1), got {tuple(rendered_alpha.shape)}")

    B, H, W, _ = rendered_depth.shape
    device = rendered_depth.device

    # Generate depth sampling bins
    if depth_bins is None:
        depth_bins = torch.linspace(depth_min, depth_max, num_samples, device=device)  # (N,)
    else:
        depth_bins = depth_bins.to(device)
        num_samples = len(depth_bins)

    # Expand to (B,H,W,N)
    depth_samples = depth_bins[None, None, None, :].expand(B, H, W, num_samples)  # (B,H,W,N)
    rendered_depth_exp = rendered_depth.expand(B, H, W, num_samples)  # (B,H,W,N)

    # Smooth indicator using sigmoid to allow gradient flow
    # free_space_weight(t, D̂) = sigmoid((D̂ - t) / τ)
    # When t << D̂: weight → 1 (free space)
    # When t >> D̂: weight → 0 (behind surface)
    tau = 2.0  # smoothness parameter (meters)
    free_space_weight = torch.sigmoid((rendered_depth_exp - depth_samples) / tau)  # (B,H,W,N)

    # Approximate opacity at each sample using a simple heuristic:
    # Since we don't have per-sample opacity from gsplat, we use a proxy:
    #   - If rendered_alpha is high, assume opacity is concentrated near rendered_depth
    #   - Use a Gaussian-like falloff: opacity(t) ≈ alpha * exp(-|t - D̂|²/σ²)
    # For free-space loss, we want to penalize ANY opacity before the surface,
    # so we use a conservative estimate: opacity(t) ≈ alpha for all t < D̂

    # Simplified proxy: assume uniform opacity distribution along ray up to rendered_depth
    # This is a coarse approximation, but sufficient for driving occupancy learning
    alpha_expanded = rendered_alpha.expand(B, H, W, num_samples)  # (B,H,W,N)
    
    # Free-space loss: penalize opacity in free-space regions
    # The loss should penalize high alpha when there's free space before the surface
    sample_penalty = alpha_expanded * free_space_weight  # (B,H,W,N)

    # Apply optional mask (e.g., exclude dynamic objects)
    if mask is not None:
        if mask.dim() == 3:
            mask = mask.unsqueeze(-1)  # (B,H,W) -> (B,H,W,1)
        mask_expanded = mask.expand(B, H, W, num_samples).float()
        loss = (sample_penalty * mask_expanded).sum() / (mask_expanded.sum() + 1e-6)
    else:
        loss = sample_penalty.mean()

    return loss
