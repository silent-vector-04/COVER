from dataclasses import dataclass
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from .dirichlet import (
    compute_dirichlet_posterior,
    compute_neighbor_conflict,
)


@dataclass
class GoGConfig:
    k: int = 3
    metric: str = "cosine"
    symmetrize: str = "union"
    add_self_loops: bool = True
    train_only: bool = True


def select_gog_graphs(train_graphs, test_graphs, cfg: GoGConfig):
    """Select graph splits for GoG construction according to the config."""
    selected = list(train_graphs)
    if not cfg.train_only and test_graphs is not None:
        selected.extend(test_graphs)
    return selected


@torch.no_grad()
def extract_embeddings(model, graphs, batch_size, device):
    """Extract graph embeddings and return them in ascending sample-id order."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    all_embeddings = []
    all_sample_ids = []

    was_training = model.training
    model.eval()
    try:
        for batch in loader:
            if not hasattr(batch, "sample_id"):
                raise ValueError("every graph must have a stable sample_id")

            batch = batch.to(device)
            embeddings = model.encode_graph(
                batch.x,
                batch.edge_index,
                batch.batch,
            )
            sample_ids = batch.sample_id.reshape(-1)
            if embeddings.size(0) != sample_ids.numel():
                raise ValueError(
                    "encode_graph must return one embedding per sample_id"
                )

            all_embeddings.append(embeddings.detach().cpu())
            all_sample_ids.append(sample_ids.detach().cpu().long())
    finally:
        model.train(was_training)

    if not all_embeddings:
        raise ValueError("graphs must contain at least one graph")

    embeddings = torch.cat(all_embeddings, dim=0)
    sample_ids = torch.cat(all_sample_ids, dim=0)
    if torch.unique(sample_ids).numel() != sample_ids.numel():
        raise ValueError("sample_id values must be unique")

    order = torch.argsort(sample_ids, stable=True)
    return embeddings[order]


@torch.no_grad()
def _extract_model_probabilities(model, graphs, batch_size, device):
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    all_probs = []
    all_sample_ids = []

    was_training = model.training
    model.eval()
    try:
        for batch in loader:
            if not hasattr(batch, "sample_id"):
                raise ValueError("every graph must have a stable sample_id")
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch)
            sample_ids = batch.sample_id.reshape(-1)
            if logits.size(0) != sample_ids.numel():
                raise ValueError("model must return one prediction per sample_id")
            all_probs.append(torch.softmax(logits, dim=-1).detach().cpu())
            all_sample_ids.append(sample_ids.detach().cpu().long())
    finally:
        model.train(was_training)

    if not all_probs:
        raise ValueError("graphs must contain at least one graph")
    probabilities = torch.cat(all_probs, dim=0)
    sample_ids = torch.cat(all_sample_ids, dim=0)
    if torch.unique(sample_ids).numel() != sample_ids.numel():
        raise ValueError("sample_id values must be unique")
    return probabilities[torch.argsort(sample_ids, stable=True)]


@torch.no_grad()
def extract_m3_inputs(model, graphs, batch_size, device):
    return (
        extract_embeddings(model, graphs, batch_size, device),
        _extract_model_probabilities(model, graphs, batch_size, device),
    )


def _directed_topk_neighbors(
    normalized_embeddings: torch.Tensor,
    k: int,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_nodes = normalized_embeddings.size(0)
    device = normalized_embeddings.device

    if num_nodes <= chunk_size:
        similarities = normalized_embeddings @ normalized_embeddings.T
        similarities.fill_diagonal_(float("-inf"))
        neighbors = torch.topk(
            similarities,
            k=k,
            dim=1,
            largest=True,
            sorted=True,
        ).indices
    else:
        neighbor_chunks = []
        all_embeddings_t = normalized_embeddings.T
        for start in range(0, num_nodes, chunk_size):
            stop = min(start + chunk_size, num_nodes)
            similarities = (
                normalized_embeddings[start:stop] @ all_embeddings_t
            )
            local_rows = torch.arange(stop - start, device=device)
            global_rows = torch.arange(start, stop, device=device)
            similarities[local_rows, global_rows] = float("-inf")
            neighbor_chunks.append(
                torch.topk(
                    similarities,
                    k=k,
                    dim=1,
                    largest=True,
                    sorted=True,
                ).indices
            )
        neighbors = torch.cat(neighbor_chunks, dim=0)

    sources = (
        torch.arange(num_nodes, device=device)
        .unsqueeze(1)
        .expand(-1, k)
        .reshape(-1)
    )
    return sources, neighbors.reshape(-1)


def cosine_knn(
    embeddings: torch.Tensor,
    k: int,
    chunk_size: int = 2048,
    return_diagnostics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict]:
    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [num_nodes, embedding_dim]")
    if not embeddings.is_floating_point():
        raise TypeError("embeddings must be a floating-point tensor")
    if not torch.isfinite(embeddings).all():
        raise ValueError("embeddings must contain only finite values")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    num_nodes = embeddings.size(0)
    if num_nodes == 0:
        raise ValueError("embeddings must contain at least one node")
    if k < 0 or k >= num_nodes:
        raise ValueError("k must satisfy 0 <= k < num_nodes")

    normalized = F.normalize(embeddings, p=2, dim=1, eps=1e-12)
    device = embeddings.device

    if k == 0:
        node_ids = torch.arange(num_nodes, device=device)
        edge_index = torch.stack([node_ids, node_ids], dim=0)
        structural = {
            "node_count": int(num_nodes),
            "directed_knn_edge_count": 0,
            "symmetrized_edge_count": 0,
            "duplicate_neighbor_count": 0,
            "isolated_node_count": int(num_nodes),
            "degree_mean": 0.0,
            "degree_std": 0.0,
            "degree_min": 0,
            "degree_max": 0,
            "zero_vector_embedding_count": int(
                (torch.linalg.vector_norm(embeddings, ord=2, dim=1) <= 1.0e-12)
                .sum().item()
            ),
        }
        return (edge_index, structural) if return_diagnostics else edge_index

    sources, targets = _directed_topk_neighbors(
        normalized,
        k,
        chunk_size,
    )

                                                                             
                                                    
    forward_codes = sources * num_nodes + targets
    reverse_codes = targets * num_nodes + sources
    node_ids = torch.arange(num_nodes, device=device)
    self_loop_codes = node_ids * num_nodes + node_ids
    edge_codes = torch.unique(
        torch.cat([forward_codes, reverse_codes, self_loop_codes]),
        sorted=True,
    )

    edge_sources = torch.div(edge_codes, num_nodes, rounding_mode="floor")
    edge_targets = edge_codes.remainder(num_nodes)
    edge_index = torch.stack([edge_sources, edge_targets], dim=0).long()
    if not return_diagnostics:
        return edge_index

    forward_codes = sources * num_nodes + targets
    non_self = edge_index[:, edge_index[0] != edge_index[1]]
    degrees = torch.bincount(non_self[0], minlength=num_nodes)
    structural = {
        "node_count": int(num_nodes),
        "directed_knn_edge_count": int(sources.numel()),
        "symmetrized_edge_count": int(non_self.size(1)),
        "duplicate_neighbor_count": int(
            sources.numel() - torch.unique(forward_codes, sorted=True).numel()
        ),
        "isolated_node_count": int((degrees == 0).sum().item()),
        "degree_mean": float(degrees.float().mean().item()),
        "degree_std": float(degrees.float().std(unbiased=False).item()),
        "degree_min": int(degrees.min().item()),
        "degree_max": int(degrees.max().item()),
        "zero_vector_embedding_count": int(
            (torch.linalg.vector_norm(embeddings, ord=2, dim=1) <= 1.0e-12)
            .sum().item()
        ),
    }
    return edge_index, structural


def _validate_edge_index(
    edge_index: torch.Tensor,
    num_nodes: int,
) -> None:
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, num_edges]")
    if edge_index.dtype != torch.long:
        raise TypeError("edge_index must have dtype torch.long")
    if num_nodes <= 0:
        raise ValueError("num_nodes must be positive")
    if edge_index.numel() > 0:
        if int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes:
            raise ValueError("edge_index contains an invalid node index")


def _component_count(edge_index: torch.Tensor, num_nodes: int) -> int:
    parents = list(range(num_nodes))

    def find(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    def union(left, right):
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    for source, target in edge_index.detach().cpu().t().tolist():
        if source != target:
            union(source, target)
    return len({find(node) for node in range(num_nodes)})


def gog_diagnostics(
    embeddings: torch.Tensor,
    edge_index: torch.Tensor,
    labels: torch.Tensor = None,
) -> dict:
    if embeddings.ndim != 2 or embeddings.size(0) == 0:
        raise ValueError("embeddings must have shape [num_nodes, embedding_dim]")
    if not embeddings.is_floating_point():
        raise TypeError("embeddings must be a floating-point tensor")
    if not torch.isfinite(embeddings).all():
        raise ValueError("embeddings must contain only finite values")

    num_nodes = embeddings.size(0)
    _validate_edge_index(edge_index, num_nodes)
    edge_index = edge_index.to(embeddings.device)
    non_self = edge_index[:, edge_index[0] != edge_index[1]]

    if non_self.size(1) == 0:
        mean_similarity = 0.0
        isolated_ratio = 1.0
    else:
        normalized = F.normalize(embeddings, p=2, dim=1, eps=1e-12)
        similarities = (
            normalized[non_self[0]] * normalized[non_self[1]]
        ).sum(dim=1)
        mean_similarity = float(similarities.mean().item())
        incident_nodes = torch.unique(non_self.reshape(-1)).numel()
        isolated_ratio = 1.0 - incident_nodes / num_nodes

    edge_homophily = None
    if labels is not None:
        labels = torch.as_tensor(labels, device=embeddings.device).reshape(-1)
        if labels.numel() != num_nodes:
            raise ValueError("labels must contain one value per GoG node")
        if non_self.size(1) == 0:
            edge_homophily = 0.0
        else:
            agreements = labels[non_self[0]] == labels[non_self[1]]
            edge_homophily = float(agreements.float().mean().item())

    return {
        "edge_homophily": edge_homophily,
        "mean_similarity": mean_similarity,
        "isolated_ratio": float(isolated_ratio),
        "num_components": _component_count(edge_index, num_nodes),
    }


def build_anchor_mask(
    model_probs: torch.Tensor,
    graphs,
) -> tuple[torch.Tensor, torch.Tensor]:
    if model_probs.ndim != 2 or model_probs.size(1) < 2:
        raise ValueError("model_probs must have shape [num_graphs, num_classes>=2]")
    if not torch.isfinite(model_probs).all():
        raise ValueError("model_probs must contain only finite values")

    num_graphs = model_probs.size(0)
    observed_positive_ids = []
    unlabeled_ids = []
    seen_ids = set()

    for graph in graphs:
        if not hasattr(graph, "sample_id"):
            raise ValueError("every graph must have a stable sample_id")
        sample_id = int(graph.sample_id)
        if sample_id in seen_ids:
            raise ValueError(f"duplicate sample_id in graphs: {sample_id}")
        if sample_id < 0 or sample_id >= num_graphs:
            raise ValueError("sample_id is outside model_probs")
        seen_ids.add(sample_id)

        if hasattr(graph, "is_observed_pos"):
            is_observed_positive = bool(graph.is_observed_pos)
        elif hasattr(graph, "pu_y"):
            is_observed_positive = int(graph.pu_y.item()) == 1
        else:
            raise ValueError("graph must contain is_observed_pos or pu_y")

        if is_observed_positive:
            observed_positive_ids.append(sample_id)
        else:
            unlabeled_ids.append(sample_id)

    if len(seen_ids) != num_graphs:
        raise ValueError("graphs and model_probs must describe the same samples")

    device = model_probs.device
    pos_idx = torch.tensor(
        sorted(observed_positive_ids),
        dtype=torch.long,
        device=device,
    )
    unl_idx = torch.tensor(
        sorted(unlabeled_ids),
        dtype=torch.long,
        device=device,
    )
    num_negative_anchors = min(pos_idx.numel(), unl_idx.numel())
    if num_negative_anchors == 0:
        neg_idx = torch.empty(0, dtype=torch.long, device=device)
    else:
        ranked = torch.argsort(
            model_probs[unl_idx, 1],
            stable=True,
        )
        neg_idx = unl_idx[ranked[:num_negative_anchors]]
    return pos_idx, neg_idx


def uniform_alpha_prior(
    num_nodes: int,
    num_classes: int,
    device=None,
    dtype=torch.float32,
) -> torch.Tensor:
    if num_nodes <= 0 or num_classes <= 1:
        raise ValueError("num_nodes must be positive and num_classes must exceed one")
    return torch.ones(
        (num_nodes, num_classes),
        device=device,
        dtype=dtype,
    )


def initialize_beta0(
    num_nodes: int,
    num_classes: int,
    pos_idx: torch.Tensor,
    neg_idx: torch.Tensor,
    anchor_evidence: float = 10.0,
    p_subgroup: torch.Tensor = None,
    c_subgroup: torch.Tensor = None,
    weak_evidence: bool = False,
    weak_evidence_scale: float = 1.0,
    device=None,
    dtype=torch.float32,
) -> torch.Tensor:
    if num_nodes <= 0 or num_classes <= 1:
        raise ValueError("num_nodes must be positive and num_classes must exceed one")
    if anchor_evidence < 0 or weak_evidence_scale < 0:
        raise ValueError("evidence scales must be non-negative")

    beta0 = torch.zeros(
        (num_nodes, num_classes),
        device=device,
        dtype=dtype,
    )
    pos_idx = torch.as_tensor(pos_idx, device=beta0.device, dtype=torch.long)
    neg_idx = torch.as_tensor(neg_idx, device=beta0.device, dtype=torch.long)
    for name, indices in (("pos_idx", pos_idx), ("neg_idx", neg_idx)):
        if indices.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if indices.numel() and (
            int(indices.min()) < 0 or int(indices.max()) >= num_nodes
        ):
            raise ValueError(f"{name} contains an invalid node index")

    if weak_evidence:
        if p_subgroup is None or c_subgroup is None:
            raise ValueError(
                "p_subgroup and c_subgroup are required for weak evidence"
            )
        p_subgroup = torch.as_tensor(
            p_subgroup,
            device=beta0.device,
            dtype=beta0.dtype,
        )
        c_subgroup = torch.as_tensor(
            c_subgroup,
            device=beta0.device,
            dtype=beta0.dtype,
        ).reshape(-1)
        if p_subgroup.shape != beta0.shape:
            raise ValueError("p_subgroup must have shape [num_nodes, num_classes]")
        if c_subgroup.shape != (num_nodes,):
            raise ValueError("c_subgroup must have shape [num_nodes]")
        if not torch.isfinite(p_subgroup).all() or not torch.isfinite(c_subgroup).all():
            raise ValueError("weak evidence inputs must contain only finite values")
        beta0 += (
            weak_evidence_scale
            * c_subgroup.unsqueeze(1)
            * p_subgroup
        )

    beta0[pos_idx, 1] += anchor_evidence
    beta0[neg_idx, 0] += anchor_evidence
    return beta0


def build_row_normalized_adjacency(
    edge_index: torch.Tensor,
    num_nodes: int,
    dtype=torch.float32,
) -> torch.Tensor:
    _validate_edge_index(edge_index, num_nodes)
    device = edge_index.device
    node_ids = torch.arange(num_nodes, device=device)
    self_loops = torch.stack([node_ids, node_ids], dim=0)
    all_edges = torch.cat([edge_index, self_loops], dim=1)

    edge_codes = torch.unique(
        all_edges[0] * num_nodes + all_edges[1],
        sorted=True,
    )
    sources = torch.div(edge_codes, num_nodes, rounding_mode="floor")
    targets = edge_codes.remainder(num_nodes)
    unique_edges = torch.stack([sources, targets], dim=0).long()

    degree = torch.bincount(sources, minlength=num_nodes).to(dtype=dtype)
    values = degree[sources].reciprocal()
    adjacency = torch.sparse_coo_tensor(
        unique_edges,
        values,
        size=(num_nodes, num_nodes),
        device=device,
        dtype=dtype,
    )
    return adjacency.coalesce()


def _ordered_graph_ids(graphs) -> list:
    sample_ids = []
    for graph in graphs:
        if not hasattr(graph, "sample_id"):
            raise ValueError("every graph must have a stable sample_id")
        sample_ids.append(int(graph.sample_id))
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample_id values must be unique")
    expected = list(range(len(sample_ids)))
    if sorted(sample_ids) != expected:
        raise ValueError("sample_id values must be contiguous from zero")
    return expected


def _stack_m2_fields(intra_cache, sample_ids, num_classes):
    probabilities = []
    confidences = []
    labels = []
    for sample_id in sample_ids:
        if sample_id not in intra_cache:
            raise KeyError(f"M2 cache is missing sample {sample_id}")
        entry = intra_cache[sample_id]
        if "p_subgroup" not in entry or "c_subgroup" not in entry:
            raise KeyError(f"sample {sample_id} is missing M2 consensus fields")
        probability = torch.as_tensor(entry["p_subgroup"]).float().reshape(-1)
        if probability.numel() != num_classes:
            raise ValueError("p_subgroup class dimension is inconsistent")
        probabilities.append(probability)
        confidences.append(float(entry["c_subgroup"]))
        labels.append(int(entry.get("y_subgroup", probability.argmax().item())))
    return (
        torch.stack(probabilities, dim=0),
        torch.tensor(confidences, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
    )


def _error_detection_metrics(targets, scores):
    targets = torch.as_tensor(targets).long().cpu()
    scores = torch.as_tensor(scores).float().cpu()
    if targets.numel() == 0 or torch.unique(targets).numel() < 2:
        return {"auroc": None, "auprc": None}

    from sklearn.metrics import average_precision_score, roc_auc_score

    return {
        "auroc": float(roc_auc_score(targets.numpy(), scores.numpy())),
        "auprc": float(
            average_precision_score(targets.numpy(), scores.numpy())
        ),
    }


def build_m3_cache(
    model,
    graphs,
    device,
    batch_size: int,
    cfg: GoGConfig,
    num_classes: int = 2,
    chunk_size: int = 2048,
    teleport: float = 0.1,
    steps: int = 20,
    tol: float = 1e-6,
    anchor_evidence: float = 10.0,
    weak_evidence: bool = False,
    weak_evidence_scale: float = 1.0,
    intra_cache=None,
    oracle_labels=None,
    output_path=None,
    precomputed_embeddings: torch.Tensor = None,
    precomputed_model_probabilities: torch.Tensor = None,
):
    started_at = time.perf_counter()
    if cfg.metric != "cosine":
        raise ValueError("the first M3 implementation supports cosine only")
    if cfg.symmetrize != "union":
        raise ValueError("the first M3 implementation supports union only")
    if not cfg.add_self_loops:
        raise ValueError("the first M3 implementation requires self-loops")
    if not cfg.train_only:
        raise ValueError("M3 diagnostic cache must be built from training graphs only")

    graphs = list(graphs)
    sample_ids = _ordered_graph_ids(graphs)
    if (precomputed_embeddings is None) != (precomputed_model_probabilities is None):
        raise ValueError(
            "precomputed embeddings and model probabilities must be supplied together"
        )
    if precomputed_embeddings is None:
        embeddings, model_probs = extract_m3_inputs(
            model, graphs, batch_size, device,
        )
    else:
        embeddings = torch.as_tensor(precomputed_embeddings).detach().cpu()
        model_probs = torch.as_tensor(
            precomputed_model_probabilities
        ).detach().cpu()
        if embeddings.ndim != 2 or embeddings.size(0) != len(sample_ids):
            raise ValueError("precomputed embeddings are not aligned with graphs")
        if model_probs.shape != (len(sample_ids), num_classes):
            raise ValueError(
                "precomputed model probabilities are not aligned with graphs"
            )
        if not embeddings.is_floating_point() or not model_probs.is_floating_point():
            raise TypeError("precomputed M3 inputs must be floating-point tensors")
        if not torch.isfinite(embeddings).all() or not torch.isfinite(model_probs).all():
            raise ValueError("precomputed M3 inputs must be finite")
    if model_probs.size(1) != num_classes:
        raise ValueError("model prediction class dimension is inconsistent")

    edge_index, structural_diagnostics = cosine_knn(
        embeddings,
        k=cfg.k,
        chunk_size=chunk_size,
        return_diagnostics=True,
    )
    adjacency = build_row_normalized_adjacency(
        edge_index,
        num_nodes=len(sample_ids),
        dtype=embeddings.dtype,
    )
    adjacency = adjacency.coalesce()
    adjacency_rows = adjacency.indices()[0]
    adjacency_row_sums = torch.zeros(
        len(sample_ids), dtype=adjacency.dtype, device=adjacency.device,
    )
    adjacency_row_sums.scatter_add_(0, adjacency_rows, adjacency.values())
    adjacency_diagnostics = {
        "adjacency_nonnegative": bool(torch.all(adjacency.values() >= 0)),
        "adjacency_finite": bool(torch.isfinite(adjacency.values()).all()),
        "adjacency_row_sum_error": float(
            (adjacency_row_sums - 1.0).abs().max().item()
        ),
        "ppr_contraction_factor": float(1.0 - teleport),
    }
    pos_idx, neg_idx = build_anchor_mask(model_probs, graphs)

    p_subgroup = None
    c_subgroup = None
    y_subgroup = None
    if intra_cache is not None:
        p_subgroup, c_subgroup, y_subgroup = _stack_m2_fields(
            intra_cache,
            sample_ids,
            num_classes,
        )
    if weak_evidence and intra_cache is None:
        raise ValueError("M2 cache is required when weak evidence is enabled")

    beta0 = initialize_beta0(
        num_nodes=len(sample_ids),
        num_classes=num_classes,
        pos_idx=pos_idx,
        neg_idx=neg_idx,
        anchor_evidence=anchor_evidence,
        p_subgroup=p_subgroup,
        c_subgroup=c_subgroup,
        weak_evidence=weak_evidence,
        weak_evidence_scale=weak_evidence_scale,
        dtype=embeddings.dtype,
    )
    posterior = compute_dirichlet_posterior(
        beta0,
        adjacency,
        num_classes=num_classes,
        teleport=teleport,
        steps=steps,
        tol=tol,
    )
    neighbor_conflict = compute_neighbor_conflict(
        posterior["p_gog"],
        edge_index,
    )

    pos_mask = torch.zeros(len(sample_ids), dtype=torch.bool)
    neg_mask = torch.zeros(len(sample_ids), dtype=torch.bool)
    pos_mask[pos_idx.cpu()] = True
    neg_mask[neg_idx.cpu()] = True
    p_gog = posterior["p_gog"].detach().cpu()
    y_gog = p_gog.argmax(dim=1)
    strength = posterior["strength"].squeeze(1).detach().cpu()
    u_epi = posterior["u_epi_gog"].detach().cpu()
    u_alea = posterior["u_alea_gog"].detach().cpu()
    neighbor_conflict = neighbor_conflict.detach().cpu()

    cache = {}
    for sample_id in sample_ids:
        cache[sample_id] = {
            "sample_id": sample_id,
            "p_gog": p_gog[sample_id],
            "y_gog": int(y_gog[sample_id].item()),
            "evidence_total": float(strength[sample_id].item()),
            "u_epi_gog": float(u_epi[sample_id].item()),
            "u_alea_gog": float(u_alea[sample_id].item()),
            "neighbor_conflict": float(neighbor_conflict[sample_id].item()),
            "is_pos_anchor": bool(pos_mask[sample_id].item()),
            "is_neg_anchor": bool(neg_mask[sample_id].item()),
        }

    selected_diagnostics = gog_diagnostics(embeddings, edge_index)
    summary = {
        "num_samples": len(sample_ids),
        "gog_k": int(cfg.k),
        "num_edges_with_self_loops": int(edge_index.size(1)),
        "num_pos_anchors": int(pos_idx.numel()),
        "num_neg_anchors": int(neg_idx.numel()),
        "mean_evidence_total": float(strength.mean().item()),
        "mean_u_epi_gog": float(u_epi.mean().item()),
        "mean_u_alea_gog": float(u_alea.mean().item()),
        "mean_neighbor_conflict": float(neighbor_conflict.mean().item()),
        "ppr_iterations_used": posterior["ppr_diagnostics"]["ppr_iterations_used"],
        "ppr_converged": posterior["ppr_diagnostics"]["ppr_converged"],
        "ppr_final_residual": posterior["ppr_diagnostics"]["ppr_final_residual"],
        "ppr_final_absolute_residual": posterior["ppr_diagnostics"]["ppr_final_absolute_residual"],
        "ppr_final_relative_residual": posterior["ppr_diagnostics"]["ppr_final_relative_residual"],
        "ppr_max_steps": posterior["ppr_diagnostics"]["ppr_max_steps"],
        "ppr_max_steps_reached": posterior["ppr_diagnostics"]["ppr_max_steps_reached"],
        "ppr_residual_history": posterior["ppr_diagnostics"]["ppr_residual_history"],
        "ppr_finite_status": posterior["ppr_diagnostics"]["ppr_finite_status"],
        "adjacency_diagnostics": adjacency_diagnostics,
        "finite_evidence_count": int(torch.isfinite(strength).sum().item()),
        "dirichlet_probability_sum_error": float(
            (p_gog.sum(dim=1) - 1.0).abs().max().item()
        ),
        "all_dirichlet_values_finite": bool(
            torch.isfinite(p_gog).all()
            and torch.isfinite(strength).all()
            and torch.isfinite(u_epi).all()
            and torch.isfinite(u_alea).all()
        ),
        "structural_diagnostics": structural_diagnostics,
        "selected_gog_diagnostics": selected_diagnostics,
        "weak_evidence": bool(weak_evidence),
    }

    if y_subgroup is not None:
        summary["p_subgroup_gog_label_agreement"] = float(
            (y_subgroup == y_gog).float().mean().item()
        )

    if oracle_labels is not None:
        oracle = torch.tensor(
            [int(oracle_labels[sample_id]) for sample_id in sample_ids],
            dtype=torch.long,
        )
        homophily_by_k = {}
        for candidate_k in range(1, min(9, len(sample_ids) - 1) + 1):
            candidate_edges = (
                edge_index
                if candidate_k == cfg.k
                else cosine_knn(
                    embeddings,
                    k=candidate_k,
                    chunk_size=chunk_size,
                )
            )
            diagnostics = gog_diagnostics(
                embeddings,
                candidate_edges,
                labels=oracle,
            )
            homophily_by_k[str(candidate_k)] = diagnostics
        summary["oracle_gog_diagnostics_by_k"] = homophily_by_k

        if y_subgroup is not None:
            pseudo_errors = (y_subgroup != oracle).long()
            detection = _error_detection_metrics(pseudo_errors, u_epi)
            summary["u_epi_error_auroc"] = detection["auroc"]
            summary["u_epi_error_auprc"] = detection["auprc"]

    summary["extra_runtime_seconds"] = time.perf_counter() - started_at
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, output_path)
    return cache, summary


__all__ = [
    "GoGConfig",
    "select_gog_graphs",
    "extract_embeddings",
    "extract_m3_inputs",
    "cosine_knn",
    "gog_diagnostics",
    "build_anchor_mask",
    "uniform_alpha_prior",
    "initialize_beta0",
    "build_row_normalized_adjacency",
    "build_m3_cache",
]
