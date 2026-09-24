import math

import torch


def _validate_diffusion_inputs(
    beta0: torch.Tensor,
    adj_sparse: torch.Tensor,
) -> torch.Tensor:
    if beta0.ndim != 2 or beta0.size(0) == 0 or beta0.size(1) <= 1:
        raise ValueError("beta0 must have shape [num_nodes, num_classes>=2]")
    if not beta0.is_floating_point():
        raise TypeError("beta0 must be a floating-point tensor")
    if not torch.isfinite(beta0).all() or torch.any(beta0 < 0):
        raise ValueError("beta0 must contain finite non-negative evidence")
    if not adj_sparse.is_sparse:
        raise TypeError("adj_sparse must be a sparse COO tensor")
    if adj_sparse.ndim != 2 or adj_sparse.shape != (
        beta0.size(0),
        beta0.size(0),
    ):
        raise ValueError("adj_sparse must have shape [num_nodes, num_nodes]")

    adj_sparse = adj_sparse.coalesce().to(
        device=beta0.device,
        dtype=beta0.dtype,
    )
    if not torch.isfinite(adj_sparse.values()).all():
        raise ValueError("adj_sparse must contain only finite values")
    if torch.any(adj_sparse.values() < 0):
        raise ValueError("adj_sparse must contain non-negative weights")
    return adj_sparse


def ppr_diffuse_evidence(
    beta0: torch.Tensor,
    adj_sparse: torch.Tensor,
    teleport: float = 0.1,
    steps: int = 20,
    tol: float = 1e-6,
    return_diagnostics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict]:
    """Diffuse class evidence over a row-normalized sparse GoG adjacency."""
    if not 0.0 <= teleport <= 1.0:
        raise ValueError("teleport must be in [0, 1]")
    if steps <= 0:
        raise ValueError("steps must be positive")
    if tol < 0:
        raise ValueError("tol must be non-negative")

    adj_sparse = _validate_diffusion_inputs(beta0, adj_sparse)
    beta = beta0.clone()
    iterations_used = 0
    final_residual = float("inf")
    final_relative_residual = float("inf")
    converged = False
    residual_history = []
    relative_epsilon = 1.0e-12
    for iteration in range(steps):
        propagated = torch.sparse.mm(adj_sparse, beta)
        new_beta = (
            (1.0 - teleport) * propagated
            + teleport * beta0
        )
        final_residual = float(torch.max(torch.abs(new_beta - beta)).item())
        new_beta_scale = float(torch.max(torch.abs(new_beta)).item())
        final_relative_residual = float(
            final_residual / max(new_beta_scale, relative_epsilon)
        )
        residual_history.append(final_residual)
        iterations_used = iteration + 1
        beta = new_beta
        if final_residual <= tol:
            converged = True
            break
    if return_diagnostics:
        return beta, {
            "ppr_iterations_used": int(iterations_used),
            "ppr_converged": bool(converged),
            "ppr_final_residual": float(final_residual),
            "ppr_final_absolute_residual": float(final_residual),
            "ppr_final_relative_residual": float(final_relative_residual),
            "ppr_max_steps": int(steps),
            "ppr_max_steps_reached": bool(not converged and iterations_used == steps),
            "ppr_relative_epsilon": relative_epsilon,
            "ppr_residual_history": residual_history,
            "ppr_finite_status": bool(
                torch.isfinite(beta).all()
                and math.isfinite(final_residual)
                and math.isfinite(final_relative_residual)
            ),
        }
    return beta


def compute_dirichlet_posterior(
    beta0: torch.Tensor,
    adj_sparse: torch.Tensor,
    num_classes: int = 2,
    teleport: float = 0.1,
    steps: int = 20,
    tol: float = 1e-6,
) -> dict:
    """Compute the GoG Dirichlet posterior and normalized uncertainties."""
    if num_classes <= 1:
        raise ValueError("num_classes must exceed one")
    if beta0.ndim != 2 or beta0.size(1) != num_classes:
        raise ValueError("beta0 class dimension must equal num_classes")

    beta_agg, ppr_diagnostics = ppr_diffuse_evidence(
        beta0,
        adj_sparse,
        teleport=teleport,
        steps=steps,
        tol=tol,
        return_diagnostics=True,
    )
    alpha_prior = torch.ones_like(beta0)
    alpha = alpha_prior + beta_agg
    strength = alpha.sum(dim=1, keepdim=True)
    p_gog = alpha / strength

    u_epi_gog = num_classes / strength.squeeze(1)
    eps = 1e-12
    entropy = -(p_gog * torch.log(p_gog + eps)).sum(dim=1)
    u_alea_gog = (entropy / math.log(num_classes)).clamp_min(0.0)

    return {
        "p_gog": p_gog,
        "u_epi_gog": u_epi_gog,
        "u_alea_gog": u_alea_gog,
        "strength": strength,
        "alpha": alpha,
        "ppr_diagnostics": ppr_diagnostics,
    }


def compute_neighbor_conflict(
    p_gog: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """Return each node's mean JS divergence to its unique GoG neighbors."""
    if p_gog.ndim != 2 or p_gog.size(0) == 0 or p_gog.size(1) <= 1:
        raise ValueError("p_gog must have shape [num_nodes, num_classes>=2]")
    if not p_gog.is_floating_point():
        raise TypeError("p_gog must be a floating-point tensor")
    if not torch.isfinite(p_gog).all() or torch.any(p_gog < 0):
        raise ValueError("p_gog must contain finite non-negative values")
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, num_edges]")
    if edge_index.dtype != torch.long:
        raise TypeError("edge_index must have dtype torch.long")

    num_nodes = p_gog.size(0)
    if edge_index.numel() > 0 and (
        int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes
    ):
        raise ValueError("edge_index contains an invalid node index")

    row_sums = p_gog.sum(dim=1, keepdim=True)
    if torch.any(row_sums <= 0):
        raise ValueError("every p_gog row must have a positive sum")
    probabilities = p_gog / row_sums
    edge_index = edge_index.to(p_gog.device)

    sources, targets = edge_index
    non_self = sources != targets
    sources = sources[non_self]
    targets = targets[non_self]
    if sources.numel() == 0:
        return torch.zeros(num_nodes, device=p_gog.device, dtype=p_gog.dtype)

    lower = torch.minimum(sources, targets)
    upper = torch.maximum(sources, targets)
    undirected_codes = torch.unique(
        lower * num_nodes + upper,
        sorted=True,
    )
    left = torch.div(undirected_codes, num_nodes, rounding_mode="floor")
    right = undirected_codes.remainder(num_nodes)

    left_probs = probabilities[left]
    right_probs = probabilities[right]
    midpoint = 0.5 * (left_probs + right_probs)
    eps = 1e-12
    left_kl = (
        left_probs
        * (torch.log(left_probs + eps) - torch.log(midpoint + eps))
    ).sum(dim=1)
    right_kl = (
        right_probs
        * (torch.log(right_probs + eps) - torch.log(midpoint + eps))
    ).sum(dim=1)
    js_divergence = (0.5 * (left_kl + right_kl)).clamp_min(0.0)

    conflict_sum = torch.zeros(
        num_nodes,
        device=p_gog.device,
        dtype=p_gog.dtype,
    )
    neighbor_count = torch.zeros_like(conflict_sum)
    conflict_sum.scatter_add_(0, left, js_divergence)
    conflict_sum.scatter_add_(0, right, js_divergence)
    neighbor_count.scatter_add_(0, left, torch.ones_like(js_divergence))
    neighbor_count.scatter_add_(0, right, torch.ones_like(js_divergence))

    return conflict_sum / neighbor_count.clamp_min(1.0)


__all__ = [
    "ppr_diffuse_evidence",
    "compute_dirichlet_posterior",
    "compute_neighbor_conflict",
]
