import math
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader
from tqdm.auto import tqdm

from .augment import make_views


@torch.no_grad()
def predict_views(model, views, device):
    if len(views) == 0:
        raise ValueError("views must contain at least one graph")

    loader = DataLoader(views, batch_size=len(views), shuffle=False)
    batch = next(iter(loader)).to(device)

    was_training = model.training
    model.eval()
    try:
        logits = model(batch.x, batch.edge_index, batch.batch)
        return torch.softmax(logits, dim=-1)
    finally:
        model.train(was_training)


def _validate_probs(probs: torch.Tensor) -> None:
    if probs.ndim == 0 or probs.size(-1) <= 1:
        raise ValueError("probs must contain at least two classes")
    if probs.numel() == 0:
        raise ValueError("probs must not be empty")


def normalized_entropy(
    probs: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    _validate_probs(probs)
    num_classes = probs.size(-1)
    entropy = -(probs * (probs + eps).log()).sum(dim=-1)
    return entropy / math.log(num_classes)


def view_confidence(
    probs: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    return 1.0 - normalized_entropy(probs, eps=eps)


def confidence_weighted_consensus(
    probs: torch.Tensor,
    conf: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, int, float]:
    _validate_probs(probs)
    if probs.ndim != 2:
        raise ValueError("probs must have shape [num_views, num_classes]")
    if conf.ndim != 1 or conf.size(0) != probs.size(0):
        raise ValueError("conf must have shape [num_views]")

    conf = conf.to(device=probs.device, dtype=probs.dtype)
    weights = conf.unsqueeze(-1)
    weight_sum = weights.sum(dim=0)

    if weight_sum.item() <= eps:
        p_intra = probs.mean(dim=0)
    else:
        p_intra = (weights * probs).sum(dim=0) / (weight_sum + eps)

    probability_sum = p_intra.sum()
    if probability_sum.item() <= eps:
        raise ValueError("consensus probabilities have a non-positive sum")
    p_intra = p_intra / probability_sum

    y_intra = int(p_intra.argmax(dim=-1).item())
    c_intra = float(view_confidence(p_intra.unsqueeze(0), eps=eps)[0].item())
    return p_intra, y_intra, c_intra


def compute_uncertainties(
    probs: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_probs(probs)
    if probs.ndim != 2:
        raise ValueError("probs must have shape [num_views, num_classes]")

    mean_probs = probs.mean(dim=0)
    u_pred = normalized_entropy(mean_probs.unsqueeze(0), eps=eps)[0]
    mean_view_entropy = normalized_entropy(probs, eps=eps).mean()
    u_aug = torch.clamp(u_pred - mean_view_entropy, min=0.0)
    return u_pred, u_aug


def build_intra_cache(
    model,
    graphs,
    cfg,
    device,
    seed,
    round_id,
    output_path=None,
):
    if cfg.num_views <= 0:
        raise ValueError("cfg.num_views must be positive when building M1 cache")

    cache = {}
    for graph in tqdm(graphs, desc="Building M1 intra cache", leave=False):
        if not hasattr(graph, "sample_id"):
            raise ValueError("every graph must have a stable sample_id")

        sample_id = int(graph.sample_id)
        if sample_id in cache:
            raise ValueError(f"duplicate sample_id in graphs: {sample_id}")

        views = make_views(
            graph,
            cfg,
            base_seed=seed,
            round_id=round_id,
        )
        probs = predict_views(model, views, device)
        conf = view_confidence(probs)
        p_intra, y_intra, c_intra = confidence_weighted_consensus(
            probs, conf
        )
        u_pred, u_aug = compute_uncertainties(probs)
        view_pred = probs.argmax(dim=-1)
        majority_y = int(
            torch.bincount(
                view_pred,
                minlength=probs.size(-1),
            ).argmax().item()
        )

        cache[sample_id] = {
            "sample_id": sample_id,
            "view_probs": probs.detach().cpu(),
            "view_conf": conf.detach().cpu(),
            "view_pred": view_pred.detach().cpu(),
            "p_intra": p_intra.detach().cpu(),
            "y_intra": y_intra,
            "c_intra": c_intra,
            "u_pred": float(u_pred.item()),
            "u_aug": float(u_aug.item()),
            "majority_y": majority_y,
        }

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, output_path)

    return cache


__all__ = [
    "predict_views",
    "normalized_entropy",
    "view_confidence",
    "confidence_weighted_consensus",
    "compute_uncertainties",
    "build_intra_cache",
]
