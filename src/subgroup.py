import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor


_EPS = 1e-12


@dataclass
class SubgroupConfig:
    enabled: bool = True
    candidate_sizes: Tuple[int, ...] = (1, 2, 4, 8)
    tradeoff_lambda: float = 0.7
    bootstrap_repeats: int = 8
    grouping_mode: str = "random"
    include_only_divisors: bool = True
    aggregation_mode: str = "mean"


def valid_candidate_sizes(
    num_views: int,
    candidates: Tuple[int, ...],
) -> List[int]:
    
    if num_views <= 0:
        raise ValueError(f"num_views must be positive, got {num_views}")

    valid = [
        int(m)
        for m in candidates
        if isinstance(m, int) and 0 < m <= num_views and num_views % m == 0
    ]
    return valid if valid else [num_views]


def _generator_device(generator: torch.Generator) -> torch.device:
    return torch.device(getattr(generator, "device", "cpu"))


def partition_random(
    num_views: int,
    subgroup_size: int,
    generator: torch.Generator,
) -> Tensor:
    
    if num_views <= 0:
        raise ValueError(f"num_views must be positive, got {num_views}")
    if subgroup_size <= 0 or num_views % subgroup_size != 0:
        raise ValueError(
            "subgroup_size must be positive and evenly divide num_views"
        )

    permutation = torch.randperm(
        num_views,
        generator=generator,
        device=_generator_device(generator),
    )
    return permutation.view(-1, subgroup_size)


def partition_by_view_embedding(
    view_embeddings: Tensor,
    subgroup_size: int,
    generator: Optional[torch.Generator] = None,
    max_iterations: int = 20,
) -> Tensor:
   
    if view_embeddings.ndim != 2:
        raise ValueError("view_embeddings must have shape [num_views, dimension]")

    num_views = view_embeddings.size(0)
    if num_views <= 0 or subgroup_size <= 0 or num_views % subgroup_size != 0:
        raise ValueError(
            "subgroup_size must be positive and evenly divide num_views"
        )
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    if generator is None:
        generator = torch.Generator().manual_seed(0)
    if not torch.isfinite(view_embeddings).all():
        return partition_random(num_views, subgroup_size, generator)

    num_groups = num_views // subgroup_size
    initial_indices = torch.randperm(
        num_views,
        generator=generator,
        device=_generator_device(generator),
    )[:num_groups].to(view_embeddings.device)
    centroids = view_embeddings[initial_indices].clone()
    previous_groups = None

    for _ in range(max_iterations):
        distances = torch.cdist(view_embeddings, centroids)
        assignment_order = distances.min(dim=1).values.argsort()
        capacities = [subgroup_size] * num_groups
        members: List[List[int]] = [[] for _ in range(num_groups)]

        for view_index in assignment_order.tolist():
            preferences = distances[view_index].argsort().tolist()
            group_index = next(
                index for index in preferences if capacities[index] > 0
            )
            members[group_index].append(view_index)
            capacities[group_index] -= 1

        groups = torch.tensor(
            members,
            dtype=torch.long,
            device=view_embeddings.device,
        )
        if previous_groups is not None and torch.equal(groups, previous_groups):
            break

        previous_groups = groups.clone()
        centroids = torch.stack(
            [view_embeddings[group].mean(dim=0) for group in groups], dim=0
        )

    return groups


def _validate_prediction_inputs(probs: Tensor, conf: Tensor) -> None:
    if probs.ndim != 2 or probs.size(0) == 0 or probs.size(1) <= 1:
        raise ValueError("probs must have shape [num_views, num_classes]")
    if conf.ndim != 1 or conf.size(0) != probs.size(0):
        raise ValueError("conf must have shape [num_views]")


def compute_local_consensus(
    probs: Tensor,
    conf: Tensor,
    groups: Tensor,
) -> Tuple[Tensor, Tensor]:
    
    _validate_prediction_inputs(probs, conf)
    if groups.ndim != 2 or groups.numel() != probs.size(0):
        raise ValueError("groups must contain every view exactly once")

    groups = groups.to(probs.device)
    if groups.min().item() < 0 or groups.max().item() >= probs.size(0):
        raise ValueError("groups contains an invalid view index")
    if torch.unique(groups).numel() != probs.size(0):
        raise ValueError("groups must contain every view exactly once")

    grouped_probs = probs[groups]
    grouped_conf = conf.to(probs.device, probs.dtype)[groups].clamp_min(0.0)
    weights = grouped_conf.unsqueeze(-1)
    weight_sums = weights.sum(dim=1)
    weighted_probs = (weights * grouped_probs).sum(dim=1) / (
        weight_sums + _EPS
    )

    zero_weight = weight_sums.squeeze(-1) <= _EPS
    if zero_weight.any():
        weighted_probs[zero_weight] = grouped_probs[zero_weight].mean(dim=1)

    probability_sums = weighted_probs.sum(dim=-1, keepdim=True)
    if (probability_sums <= _EPS).any():
        raise ValueError("local consensus has a non-positive probability sum")
    subgroup_probs = weighted_probs / probability_sums
    subgroup_labels = subgroup_probs.argmax(dim=-1)
    return subgroup_probs, subgroup_labels


def quality_score(
    view_labels: Tensor,
    groups: Tensor,
    subgroup_labels: Tensor,
) -> float:
    
    if view_labels.ndim != 1 or subgroup_labels.ndim != 1 or groups.ndim != 2:
        raise ValueError("labels must be 1D and groups must be 2D")
    if groups.size(0) != subgroup_labels.size(0):
        raise ValueError("one subgroup label is required per group")

    groups = groups.to(view_labels.device)
    assigned_labels = subgroup_labels.to(view_labels.device).unsqueeze(-1)
    agreements = view_labels[groups] == assigned_labels
    return float(agreements.float().mean().item())


def exploration_score(subgroup_labels: Tensor) -> float:
    
    if subgroup_labels.ndim != 1 or subgroup_labels.numel() == 0:
        raise ValueError("subgroup_labels must be a non-empty 1D tensor")
    return float(
        torch.unique(subgroup_labels).numel() / subgroup_labels.numel()
    )


def evaluate_candidate_size(
    probs: Tensor,
    conf: Tensor,
    view_labels: Tensor,
    m: int,
    repeats: int,
    seed: int,
) -> Dict[str, object]:
    
    _validate_prediction_inputs(probs, conf)
    if view_labels.ndim != 1 or view_labels.size(0) != probs.size(0):
        raise ValueError("view_labels must have shape [num_views]")
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if m <= 0 or probs.size(0) % m != 0:
        raise ValueError("m must be positive and evenly divide num_views")

    q_values = []
    e_values = []
    last_groups = None
    last_probs = None
    last_labels = None
    last_confs = None

    for repeat in range(repeats):
        generator = torch.Generator().manual_seed(seed + repeat)
        groups = partition_random(probs.size(0), m, generator).to(probs.device)
        subgroup_probs, subgroup_labels = compute_local_consensus(
            probs, conf, groups
        )
        subgroup_confs = conf.to(probs.device, probs.dtype)[groups].mean(dim=1)

        q_values.append(quality_score(view_labels, groups, subgroup_labels))
        e_values.append(exploration_score(subgroup_labels))
        last_groups = groups
        last_probs = subgroup_probs
        last_labels = subgroup_labels
        last_confs = subgroup_confs

    q_tensor = torch.tensor(q_values, dtype=torch.float64)
    e_tensor = torch.tensor(e_values, dtype=torch.float64)
    return {
        "m": int(m),
        "q_mean": float(q_tensor.mean().item()),
        "q_std": float(q_tensor.std(unbiased=False).item()),
        "e_mean": float(e_tensor.mean().item()),
        "e_std": float(e_tensor.std(unbiased=False).item()),
        "consensus_probs": last_probs,
        "consensus_labels": last_labels,
        "consensus_confs": last_confs,
        "groups": last_groups,
    }


def pareto_front(points: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
   
    if not points:
        raise ValueError("points must contain at least one candidate")

    front = []
    for index, point in enumerate(points):
        q_value = float(point["q_mean"])
        e_value = float(point["e_mean"])
        dominated = False

        for other_index, other in enumerate(points):
            if index == other_index:
                continue
            other_q = float(other["q_mean"])
            other_e = float(other["e_mean"])
            if (
                other_q >= q_value
                and other_e >= e_value
                and (other_q > q_value or other_e > e_value)
            ):
                dominated = True
                break

        if not dominated:
            front.append(point)
    return front


def pareto_select_m_star(
    candidates_results: List[Dict[str, object]],
    tradeoff_lambda: float,
) -> Dict[str, object]:
    
    if not 0.0 <= tradeoff_lambda <= 1.0:
        raise ValueError("tradeoff_lambda must be in [0, 1]")

    front = pareto_front(candidates_results)
    q_values = torch.tensor(
        [float(item["q_mean"]) for item in front], dtype=torch.float64
    )
    e_values = torch.tensor(
        [float(item["e_mean"]) for item in front], dtype=torch.float64
    )

    q_denominator = q_values.max() - q_values.min()
    e_denominator = e_values.max() - e_values.min()
    q_normalization_denominator_was_zero = q_denominator.item() == 0.0
    e_normalization_denominator_was_zero = e_denominator.item() == 0.0
    if q_normalization_denominator_was_zero:
        q_denominator = torch.tensor(1.0, dtype=q_values.dtype)
    if e_normalization_denominator_was_zero:
        e_denominator = torch.tensor(1.0, dtype=e_values.dtype)

    q_normalized = (q_values - q_values.min()) / q_denominator
    e_normalized = (e_values - e_values.min()) / e_denominator
    distances = torch.sqrt(
        tradeoff_lambda * (1.0 - q_normalized).pow(2)
        + (1.0 - tradeoff_lambda) * (1.0 - e_normalized).pow(2)
    )
    best_index = int(distances.argmin().item())
    best = dict(front[best_index])
    best["q_hat"] = float(q_normalized[best_index].item())
    best["e_hat"] = float(e_normalized[best_index].item())
    best["distance"] = float(distances[best_index].item())
    best["pareto_candidates"] = [int(item["m"]) for item in front]
                                                                           
                                                                           
    best["q_normalization_denominator_was_zero"] = (
        q_normalization_denominator_was_zero
    )
    best["e_normalization_denominator_was_zero"] = (
        e_normalization_denominator_was_zero
    )
    return best


def _subgroup_confidence(probs: Tensor) -> Tensor:
    entropy = -(probs * (probs + _EPS).log()).sum(dim=-1)
    return 1.0 - entropy / math.log(probs.size(-1))


def _validate_partition_complete(groups: Tensor, num_views: int) -> None:
    
    groups = torch.as_tensor(groups, dtype=torch.long)
    if groups.ndim != 2 or groups.numel() != num_views:
        raise ValueError("subgroup partition must contain each view exactly once")
    flattened = groups.reshape(-1)
    if flattened.numel() != torch.unique(flattened).numel():
        raise ValueError("subgroup partition repeats a view")
    if not torch.equal(
        flattened.sort().values.cpu(), torch.arange(num_views, dtype=torch.long),
    ):
        raise ValueError("subgroup partition omits or adds a view")


def precompute_subgroup_candidates(
    probs: Tensor,
    conf: Tensor,
    cfg: SubgroupConfig,
    seed: int,
) -> Dict[str, object]:
   
    _validate_prediction_inputs(probs, conf)
    if not cfg.enabled:
        raise ValueError("SubgroupConfig.enabled must be true")
    if cfg.grouping_mode != "random":
        raise ValueError("precomputed M2 candidates require random grouping")
    if not cfg.include_only_divisors:
        raise ValueError("precomputed M2 candidates require include_only_divisors=true")
    if cfg.bootstrap_repeats <= 0:
        raise ValueError("bootstrap_repeats must be positive")

    num_views = int(probs.size(0))
    view_labels = probs.argmax(dim=-1)
    candidates = valid_candidate_sizes(num_views, cfg.candidate_sizes)
    records: List[Dict[str, object]] = []

    for m in candidates:
        q_values: List[float] = []
        e_values: List[float] = []
        bootstrap_groups: List[Tensor] = []
        bootstrap_seeds: List[int] = []
        for repeat in range(cfg.bootstrap_repeats):
            partition_seed = int(seed + repeat)
            generator = torch.Generator().manual_seed(partition_seed)
            groups = partition_random(num_views, m, generator).to(probs.device)
            _validate_partition_complete(groups.detach().cpu(), num_views)
            local_probs, local_labels = compute_local_consensus(probs, conf, groups)
            q_values.append(quality_score(view_labels, groups, local_labels))
            e_values.append(exploration_score(local_labels))
            bootstrap_groups.append(groups.detach().cpu().clone())
            bootstrap_seeds.append(partition_seed)

                                                                             
                                                                               
        final_partition_seed = int(seed + cfg.bootstrap_repeats)
        final_generator = torch.Generator().manual_seed(final_partition_seed)
        final_groups = partition_random(num_views, m, final_generator).to(probs.device)
        _validate_partition_complete(final_groups.detach().cpu(), num_views)
        final_probs, final_labels = compute_local_consensus(probs, conf, final_groups)
        final_confs = conf.to(probs.device, probs.dtype)[final_groups].mean(dim=1)
        final_p_subgroup = aggregate_subgroup_consensus(
            final_probs, final_confs, aggregation_mode=cfg.aggregation_mode,
        )
        q_tensor = torch.tensor(q_values, dtype=torch.float64)
        e_tensor = torch.tensor(e_values, dtype=torch.float64)
        records.append({
            "m": int(m),
            "q_values": [float(value) for value in q_values],
            "e_values": [float(value) for value in e_values],
            "q_mean": float(q_tensor.mean().item()),
            "q_std": float(q_tensor.std(unbiased=False).item()),
            "e_mean": float(e_tensor.mean().item()),
            "e_std": float(e_tensor.std(unbiased=False).item()),
            "bootstrap_partition_seeds": bootstrap_seeds,
            "bootstrap_groups": bootstrap_groups,
            "final_partition_seed": final_partition_seed,
            "final_groups": final_groups.detach().cpu().clone(),
            "final_subgroup_probs": final_probs.detach().cpu().clone(),
            "final_subgroup_labels": final_labels.detach().cpu().clone(),
            "final_subgroup_confs": final_confs.detach().cpu().clone(),
            "final_p_subgroup": final_p_subgroup.detach().cpu().clone(),
            "final_y_subgroup": int(final_p_subgroup.argmax().item()),
            "final_c_subgroup": float(_subgroup_confidence(final_p_subgroup).item()),
        })

    front = pareto_front(records)
    return {
        "num_views": num_views,
        "sample_seed": int(seed),
        "candidate_sizes": [int(value) for value in candidates],
        "bootstrap_repeats": int(cfg.bootstrap_repeats),
        "aggregation_mode": cfg.aggregation_mode,
        "candidates": records,
        "pareto_candidates": [int(item["m"]) for item in front],
    }


def select_precomputed_subgroup_consensus(
    precomputed: Dict[str, object],
    tradeoff_lambda: float,
) -> Dict[str, object]:
    
    candidates = list(precomputed.get("candidates", []))
    if not candidates:
        raise ValueError("precomputed M2 candidate table is empty")
    selected = pareto_select_m_star(candidates, tradeoff_lambda)
    m_star = int(selected["m"])
    matching = [item for item in candidates if int(item["m"]) == m_star]
    if len(matching) != 1:
        raise RuntimeError("precomputed M2 selected an ambiguous candidate")
    final = matching[0]
    return {
        "p_subgroup": torch.as_tensor(final["final_p_subgroup"]).detach().cpu().clone(),
        "y_subgroup": int(final["final_y_subgroup"]),
        "c_subgroup": float(final["final_c_subgroup"]),
        "m_star": m_star,
        "q_star": float(selected["q_mean"]),
        "e_star": float(selected["e_mean"]),
        "q_hat": float(selected["q_hat"]),
        "e_hat": float(selected["e_hat"]),
        "distance": float(selected["distance"]),
        "pareto_candidates": list(selected["pareto_candidates"]),
        "q_normalization_denominator_was_zero": bool(
            selected["q_normalization_denominator_was_zero"]
        ),
        "e_normalization_denominator_was_zero": bool(
            selected["e_normalization_denominator_was_zero"]
        ),
        "groups": torch.as_tensor(final["final_groups"]).detach().cpu().clone(),
        "subgroup_probs": torch.as_tensor(final["final_subgroup_probs"]).detach().cpu().clone(),
        "subgroup_labels": torch.as_tensor(final["final_subgroup_labels"]).detach().cpu().clone(),
        "subgroup_confs": torch.as_tensor(final["final_subgroup_confs"]).detach().cpu().clone(),
        "candidate_results": candidates,
        "aggregation_mode": precomputed["aggregation_mode"],
    }


def validate_precomputed_subgroup_candidates(
    precomputed: Dict[str, object],
) -> Dict[str, object]:
    
    num_views = int(precomputed.get("num_views", 0))
    candidates = list(precomputed.get("candidates", []))
    if num_views <= 0 or not candidates:
        raise ValueError("precomputed M2 candidate table is malformed")
    expected_front = [int(item["m"]) for item in pareto_front(candidates)]
    if list(precomputed.get("pareto_candidates", [])) != expected_front:
        raise RuntimeError("cached M2 Pareto front disagrees with dominance relation")
    q_e_valid = True
    partitions_complete = True
    finite = True
    for candidate in candidates:
        for name in ("q_mean", "q_std", "e_mean", "e_std"):
            finite &= math.isfinite(float(candidate[name]))
        for value in candidate["q_values"] + candidate["e_values"]:
            finite &= math.isfinite(float(value))
            q_e_valid &= 0.0 <= float(value) <= 1.0
        q_e_valid &= 0.0 <= float(candidate["q_mean"]) <= 1.0
        q_e_valid &= 0.0 <= float(candidate["e_mean"]) <= 1.0
        q_e_valid &= float(candidate["q_std"]) >= 0.0
        q_e_valid &= float(candidate["e_std"]) >= 0.0
        for groups in candidate["bootstrap_groups"]:
            try:
                _validate_partition_complete(groups, num_views)
            except ValueError:
                partitions_complete = False
        try:
            _validate_partition_complete(candidate["final_groups"], num_views)
        except ValueError:
            partitions_complete = False
        for tensor_key in (
            "final_subgroup_probs", "final_subgroup_confs", "final_p_subgroup",
        ):
            finite &= bool(torch.isfinite(torch.as_tensor(candidate[tensor_key])).all())
    return {
        "q_e_valid": bool(q_e_valid and finite),
        "pareto_contracts_passed": True,
        "bootstrap_partitions_complete": bool(partitions_complete),
        "all_values_finite": bool(finite),
        "candidate_count": len(candidates),
        "pareto_front_size": len(expected_front),
    }


def aggregate_subgroup_consensus(
    local_probs: Tensor,
    mean_view_confs: Tensor,
    aggregation_mode: str = "mean",
) -> Tensor:
    
    if local_probs.ndim != 2 or local_probs.size(0) == 0:
        raise ValueError("local_probs must have shape [num_groups, num_classes]")
    if mean_view_confs.ndim != 1 or mean_view_confs.size(0) != local_probs.size(0):
        raise ValueError("mean_view_confs must have shape [num_groups]")

    if aggregation_mode == "mean":
        consensus = local_probs.mean(dim=0)
    elif aggregation_mode == "mean_view_confidence":
        weights = mean_view_confs.to(
            local_probs.device, local_probs.dtype
        ).clamp_min(0.0)
        if weights.sum().item() <= _EPS:
            consensus = local_probs.mean(dim=0)
        else:
            consensus = (weights.unsqueeze(-1) * local_probs).sum(dim=0) / (
                weights.sum() + _EPS
            )
    elif aggregation_mode == "consensus_confidence":
        weights = _subgroup_confidence(local_probs).clamp_min(0.0)
        if weights.sum().item() <= _EPS:
            consensus = local_probs.mean(dim=0)
        else:
            consensus = (weights.unsqueeze(-1) * local_probs).sum(dim=0) / (
                weights.sum() + _EPS
            )
    else:
        raise ValueError(
            f"unsupported aggregation_mode: {aggregation_mode}"
        )
    return consensus / consensus.sum().clamp_min(_EPS)


def select_subgroup_consensus(
    probs: Tensor,
    conf: Tensor,
    cfg: SubgroupConfig,
    seed: int,
    view_embeddings: Optional[Tensor] = None,
) -> Dict[str, object]:
    
    _validate_prediction_inputs(probs, conf)
    if not cfg.enabled:
        raise ValueError("SubgroupConfig.enabled must be true")

    view_labels = probs.argmax(dim=-1)
    candidates = valid_candidate_sizes(probs.size(0), cfg.candidate_sizes)
    candidate_results = [
        evaluate_candidate_size(
            probs,
            conf,
            view_labels,
            m,
            cfg.bootstrap_repeats,
            seed,
        )
        for m in candidates
    ]
    selected = pareto_select_m_star(
        candidate_results, cfg.tradeoff_lambda
    )
    m_star = int(selected["m"])

    final_generator = torch.Generator().manual_seed(
        seed + cfg.bootstrap_repeats
    )
    if cfg.grouping_mode == "random":
        groups = partition_random(
            probs.size(0), m_star, final_generator
        ).to(probs.device)
    elif cfg.grouping_mode == "embedding_cluster":
        if view_embeddings is None:
            raise ValueError(
                "view_embeddings is required for embedding_cluster mode"
            )
        groups = partition_by_view_embedding(
            view_embeddings,
            m_star,
            generator=final_generator,
        ).to(probs.device)
    else:
        raise ValueError(f"unsupported grouping_mode: {cfg.grouping_mode}")

    local_probs, local_labels = compute_local_consensus(probs, conf, groups)
    local_confs = conf.to(probs.device, probs.dtype)[groups].mean(dim=1)
    p_subgroup = aggregate_subgroup_consensus(
        local_probs,
        local_confs,
        aggregation_mode=cfg.aggregation_mode,
    )

    return {
        "p_subgroup": p_subgroup,
        "y_subgroup": int(p_subgroup.argmax().item()),
        "c_subgroup": float(_subgroup_confidence(p_subgroup).item()),
        "m_star": m_star,
        "q_star": float(selected["q_mean"]),
        "e_star": float(selected["e_mean"]),
        "pareto_candidates": selected["pareto_candidates"],
        "groups": groups,
        "subgroup_probs": local_probs,
        "subgroup_labels": local_labels,
        "subgroup_confs": local_confs,
        "candidate_results": candidate_results,
        "aggregation_mode": cfg.aggregation_mode,
    }


def get_intra_final_probability(
    cache_entry: Dict[str, object],
    m2_enabled: bool,
) -> Tensor:
    
    if m2_enabled:
        if "p_subgroup" not in cache_entry:
            raise KeyError("p_subgroup is missing while M2 is enabled")
        return cache_entry["p_subgroup"]
    return cache_entry["p_intra"]


def _precision_from_labels(
    predictions: Sequence[int],
    oracle_labels: Sequence[int],
) -> Dict[str, float]:
    correct = sum(
        int(prediction == oracle)
        for prediction, oracle in zip(predictions, oracle_labels)
    )
    predicted_positive = sum(int(prediction == 1) for prediction in predictions)
    true_positive = sum(
        int(prediction == 1 and oracle == 1)
        for prediction, oracle in zip(predictions, oracle_labels)
    )
    return {
        "accuracy": correct / len(predictions),
        "positive_precision": (
            true_positive / predicted_positive if predicted_positive else 0.0
        ),
        "predicted_positive": predicted_positive,
    }


def update_intra_cache_with_subgroups(
    intra_cache: Dict[int, Dict[str, object]],
    cfg: SubgroupConfig,
    seed: int,
    oracle_labels: Optional[Dict[int, int]] = None,
) -> Dict[str, object]:
    
    if not intra_cache:
        raise ValueError("intra_cache must not be empty")

    started_at = time.perf_counter()
    candidate_q: Dict[int, List[float]] = {}
    candidate_e: Dict[int, List[float]] = {}
    fixed_predictions: Dict[int, List[int]] = {}
    selected_counts: Dict[int, int] = {}
    auto_predictions: List[int] = []
    global_predictions: List[int] = []
    ordered_oracle: List[int] = []

    for sample_id in sorted(intra_cache):
        entry = intra_cache[sample_id]
        if "view_probs" not in entry or "view_conf" not in entry:
            raise KeyError(
                f"sample {sample_id} is missing view_probs or view_conf"
            )

        probs = entry["view_probs"]
        conf = entry["view_conf"]
        sample_seed = seed + 1000 * int(sample_id)
        result = select_subgroup_consensus(probs, conf, cfg, sample_seed)

        p_subgroup = result["p_subgroup"].detach().cpu()
        entry.update({
            "p_subgroup": p_subgroup,
            "y_subgroup": int(result["y_subgroup"]),
            "c_subgroup": float(result["c_subgroup"]),
            "selected_m": int(result["m_star"]),
            "quality_q": float(result["q_star"]),
            "exploration_e": float(result["e_star"]),
            "p_intra_final": p_subgroup,
            "subgroup_aggregation": cfg.aggregation_mode,
        })

        selected_m = int(result["m_star"])
        selected_counts[selected_m] = selected_counts.get(selected_m, 0) + 1
        auto_predictions.append(int(result["y_subgroup"]))
        global_predictions.append(int(entry["y_intra"]))

        for candidate in result["candidate_results"]:
            m = int(candidate["m"])
            candidate_q.setdefault(m, []).append(float(candidate["q_mean"]))
            candidate_e.setdefault(m, []).append(float(candidate["e_mean"]))
            fixed_probability = aggregate_subgroup_consensus(
                candidate["consensus_probs"],
                candidate["consensus_confs"],
                aggregation_mode=cfg.aggregation_mode,
            )
            fixed_predictions.setdefault(m, []).append(
                int(fixed_probability.argmax().item())
            )

        if oracle_labels is not None:
            if int(sample_id) not in oracle_labels:
                raise KeyError(f"oracle label missing for sample {sample_id}")
            ordered_oracle.append(int(oracle_labels[int(sample_id)]))

    candidate_metrics = {
        str(m): {
            "q_mean": sum(candidate_q[m]) / len(candidate_q[m]),
            "e_mean": sum(candidate_e[m]) / len(candidate_e[m]),
        }
        for m in sorted(candidate_q)
    }
    disagreement_count = sum(
        int(global_label != subgroup_label)
        for global_label, subgroup_label in zip(
            global_predictions, auto_predictions
        )
    )
    summary: Dict[str, object] = {
        "num_samples": len(intra_cache),
        "aggregation_mode": cfg.aggregation_mode,
        "candidate_metrics": candidate_metrics,
        "m_star_distribution": {
            str(m): selected_counts[m] for m in sorted(selected_counts)
        },
        "m1_m2_disagreement_rate": disagreement_count / len(intra_cache),
        "extra_runtime_seconds": time.perf_counter() - started_at,
    }

    if oracle_labels is not None:
        summary["auto_oracle_metrics"] = _precision_from_labels(
            auto_predictions, ordered_oracle
        )
        summary["fixed_m_oracle_metrics"] = {
            str(m): _precision_from_labels(predictions, ordered_oracle)
            for m, predictions in sorted(fixed_predictions.items())
        }

    return summary


__all__ = [
    "SubgroupConfig",
    "valid_candidate_sizes",
    "partition_random",
    "partition_by_view_embedding",
    "compute_local_consensus",
    "quality_score",
    "exploration_score",
    "evaluate_candidate_size",
    "pareto_front",
    "pareto_select_m_star",
    "precompute_subgroup_candidates",
    "select_precomputed_subgroup_consensus",
    "validate_precomputed_subgroup_candidates",
    "aggregate_subgroup_consensus",
    "select_subgroup_consensus",
    "get_intra_final_probability",
    "update_intra_cache_with_subgroups",
]
