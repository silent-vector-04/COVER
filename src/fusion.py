import torch

from .state import UNLABELED


def robust_quantile_normalize(
    x: torch.Tensor,
    q_low: float = 0.05,
    q_high: float = 0.95,
    eps: float = 1e-12,
) -> torch.Tensor:
    if x.ndim != 1 or x.numel() == 0:
        raise ValueError("x must be a non-empty one-dimensional tensor")
    if not x.is_floating_point():
        raise TypeError("x must be a floating-point tensor")
    if not torch.isfinite(x).all():
        raise ValueError("x must contain only finite values")
    if not 0.0 <= q_low < q_high <= 1.0:
        raise ValueError("quantiles must satisfy 0 <= q_low < q_high <= 1")
    if eps <= 0:
        raise ValueError("eps must be positive")

    low = torch.quantile(x, q_low)
    high = torch.quantile(x, q_high)
    return ((x - low) / (high - low + eps)).clamp(0.0, 1.0)


def harmonic_confidence(
    c1: torch.Tensor,
    c2: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    if not torch.is_tensor(c1) or not torch.is_tensor(c2):
        raise TypeError("c1 and c2 must be tensors")
    if not torch.isfinite(c1).all() or not torch.isfinite(c2).all():
        raise ValueError("confidences must contain only finite values")
    if torch.any(c1 < 0) or torch.any(c2 < 0):
        raise ValueError("confidences must be non-negative")
    if eps <= 0:
        raise ValueError("eps must be positive")
    return 2.0 * c1 * c2 / (c1 + c2 + eps)


def _validate_fusion_inputs(
    u_intra: torch.Tensor,
    p_subgroup: torch.Tensor,
    u_gog: torch.Tensor,
    p_gog: torch.Tensor,
) -> None:
    if u_intra.ndim != 1 or u_gog.ndim != 1:
        raise ValueError("uncertainties must be one-dimensional")
    if p_subgroup.ndim != 2 or p_gog.ndim != 2:
        raise ValueError("probabilities must have shape [num_samples, classes]")
    if p_subgroup.shape != p_gog.shape:
        raise ValueError("p_subgroup and p_gog must have the same shape")
    if p_subgroup.size(1) < 2:
        raise ValueError("probabilities must contain at least two classes")
    if u_intra.shape != u_gog.shape or u_intra.size(0) != p_gog.size(0):
        raise ValueError("uncertainties and probabilities must align by sample")

    tensors = (u_intra, u_gog, p_subgroup, p_gog)
    if not all(tensor.is_floating_point() for tensor in tensors):
        raise TypeError("fusion inputs must be floating-point tensors")
    if not all(torch.isfinite(tensor).all() for tensor in tensors):
        raise ValueError("fusion inputs must contain only finite values")
    if torch.any(p_subgroup < 0) or torch.any(p_gog < 0):
        raise ValueError("probabilities must be non-negative")
    if torch.any(p_subgroup.sum(dim=1) <= 0) or torch.any(
        p_gog.sum(dim=1) <= 0
    ):
        raise ValueError("every probability row must have a positive sum")


def fuse_uncertainties_and_distributions(
    u_intra: torch.Tensor,
    p_subgroup: torch.Tensor,
    u_gog: torch.Tensor,
    p_gog: torch.Tensor,
    q_low: float = 0.05,
    q_high: float = 0.95,
    eps: float = 1e-12,
) -> dict:
    _validate_fusion_inputs(u_intra, p_subgroup, u_gog, p_gog)
    if p_subgroup.device != p_gog.device:
        raise ValueError("probability tensors must be on the same device")

    device = p_subgroup.device
    dtype = p_subgroup.dtype
    u_intra = u_intra.to(device=device, dtype=dtype)
    u_gog = u_gog.to(device=device, dtype=dtype)
    p_gog = p_gog.to(dtype=dtype)

    p_subgroup = p_subgroup / p_subgroup.sum(dim=1, keepdim=True)
    p_gog = p_gog / p_gog.sum(dim=1, keepdim=True)
    u_intra_normalized = robust_quantile_normalize(
        u_intra,
        q_low=q_low,
        q_high=q_high,
        eps=eps,
    )
    u_gog_normalized = robust_quantile_normalize(
        u_gog,
        q_low=q_low,
        q_high=q_high,
        eps=eps,
    )
    c_intra = 1.0 - u_intra_normalized
    c_gog = 1.0 - u_gog_normalized
    c_joint = harmonic_confidence(c_intra, c_gog, eps=eps)

    denominator = c_intra + c_gog
    numerator = (
        c_intra.unsqueeze(1) * p_subgroup
        + c_gog.unsqueeze(1) * p_gog
    )
    p_joint = numerator / (denominator.unsqueeze(1) + eps)

    zero_confidence = denominator <= eps
    if zero_confidence.any():
        p_joint[zero_confidence] = 0.5 * (
            p_subgroup[zero_confidence] + p_gog[zero_confidence]
        )
    p_joint = p_joint / p_joint.sum(dim=1, keepdim=True).clamp_min(eps)

    y_joint = p_joint.argmax(dim=1)
    top_two = torch.topk(p_joint, k=2, dim=1).values
    margin = top_two[:, 0] - top_two[:, 1]
    return {
        "u_intra_normalized": u_intra_normalized,
        "u_gog_normalized": u_gog_normalized,
        "c_intra": c_intra,
        "c_gog": c_gog,
        "c_joint": c_joint,
        "p_joint": p_joint,
        "y_joint": y_joint,
        "margin": margin,
    }


def _take_highest_confidence(
    candidate_indices: torch.Tensor,
    confidence: torch.Tensor,
    quota: int,
) -> torch.Tensor:
    if quota <= 0 or candidate_indices.numel() == 0:
        return candidate_indices[:0]
    order = torch.argsort(
        confidence[candidate_indices],
        descending=True,
        stable=True,
    )
    return candidate_indices[order[:quota]]


def first_stage_admission(
    y_subgroup: torch.Tensor,
    y_gog: torch.Tensor,
    c_joint: torch.Tensor,
    margin: torch.Tensor,
    pool_state: torch.Tensor,
    prior: float,
    joint_threshold: float = 0.80,
    margin_min: float = 0.20,
    round_fraction: float = 0.25,
    pu_y: torch.Tensor = None,
) -> dict:
    if not 0.0 <= prior <= 1.0:
        raise ValueError("prior must be in [0, 1]")
    if not 0.0 <= joint_threshold <= 1.0:
        raise ValueError("joint_threshold must be in [0, 1]")
    if not 0.0 <= margin_min <= 1.0:
        raise ValueError("margin_min must be in [0, 1]")
    if not 0.0 <= round_fraction <= 1.0:
        raise ValueError("round_fraction must be in [0, 1]")
    if c_joint.ndim != 1 or c_joint.numel() == 0:
        raise ValueError("c_joint must be a non-empty one-dimensional tensor")
    if not c_joint.is_floating_point() or not margin.is_floating_point():
        raise TypeError("c_joint and margin must be floating-point tensors")

    num_samples = c_joint.numel()
    inputs = (y_subgroup, y_gog, margin, pool_state)
    if any(tensor.ndim != 1 or tensor.numel() != num_samples for tensor in inputs):
        raise ValueError("all admission inputs must align by sample")
    if not torch.isfinite(c_joint).all() or not torch.isfinite(margin).all():
        raise ValueError("confidence and margin must contain only finite values")

    device = c_joint.device
    y_subgroup = y_subgroup.to(device=device, dtype=torch.long)
    y_gog = y_gog.to(device=device, dtype=torch.long)
    margin = margin.to(device=device, dtype=c_joint.dtype)
    pool_state = pool_state.to(device=device, dtype=torch.long)
    if torch.any((y_subgroup < 0) | (y_subgroup > 1)) or torch.any(
        (y_gog < 0) | (y_gog > 1)
    ):
        raise ValueError("M4 first-stage admission expects binary labels")

    unlabeled_mask = pool_state == UNLABELED
    if pu_y is not None:
        if pu_y.ndim != 1 or pu_y.numel() != num_samples:
            raise ValueError("pu_y must align with admission inputs")
        pu_y = pu_y.to(device=device, dtype=torch.long)
        unlabeled_mask &= pu_y == 0

    candidate_mask = (
        (y_subgroup == y_gog)
        & (c_joint >= joint_threshold)
        & (margin >= margin_min)
        & unlabeled_mask
    )
    unlabeled_count = int(unlabeled_mask.sum().item())
    max_pos_accept = int(round(prior * unlabeled_count * round_fraction))
    max_neg_accept = int(
        round((1.0 - prior) * unlabeled_count * round_fraction)
    )

    candidate_indices = torch.nonzero(candidate_mask, as_tuple=False).flatten()
    positive_candidates = candidate_indices[y_subgroup[candidate_indices] == 1]
    negative_candidates = candidate_indices[y_subgroup[candidate_indices] == 0]
    accepted_positive = _take_highest_confidence(
        positive_candidates,
        c_joint,
        max_pos_accept,
    )
    accepted_negative = _take_highest_confidence(
        negative_candidates,
        c_joint,
        max_neg_accept,
    )

    accept_mask = torch.zeros(num_samples, dtype=torch.bool, device=device)
    accept_mask[accepted_positive] = True
    accept_mask[accepted_negative] = True
    quota_truncated_mask = candidate_mask & ~accept_mask
    return {
        "accept_mask": accept_mask,
        "candidate_mask": candidate_mask,
        "quota_truncated_mask": quota_truncated_mask,
        "max_pos_accept": max_pos_accept,
        "max_neg_accept": max_neg_accept,
        "num_pos_candidates": int(positive_candidates.numel()),
        "num_neg_candidates": int(negative_candidates.numel()),
        "num_pos_accepted": int(accepted_positive.numel()),
        "num_neg_accepted": int(accepted_negative.numel()),
        "unlabeled_count": unlabeled_count,
    }


__all__ = [
    "robust_quantile_normalize",
    "harmonic_confidence",
    "fuse_uncertainties_and_distributions",
    "first_stage_admission",
]
