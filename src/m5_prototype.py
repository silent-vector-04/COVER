
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import torch

from .records import DynamicsEpisode
from .state import ACCEPTED


def _validated_ids(values, num_samples: int, name: str) -> list[int]:
    ids = sorted({int(value) for value in values})
    if ids and (ids[0] < 0 or ids[-1] >= num_samples):
        raise ValueError(f"{name} contains an invalid sample_id")
    return ids


def _joint_embedding_valid(
    mid: torch.Tensor,
    late: torch.Tensor,
    norm_epsilon: float,
) -> tuple[bool, str | None]:
    if not torch.isfinite(mid).all():
        return False, "nonfinite_mid_embedding"
    if not torch.isfinite(late).all():
        return False, "nonfinite_late_embedding"
    if float(torch.linalg.vector_norm(mid).item()) <= norm_epsilon:
        return False, "zero_mid_embedding"
    if float(torch.linalg.vector_norm(late).item()) <= norm_epsilon:
        return False, "zero_late_embedding"
    return True, None


def _lowest_uncertainty(ids: Iterable[int], uncertainty: torch.Tensor, topk: int) -> list[int]:
    ordered = sorted(
        {int(sample_id) for sample_id in ids},
        key=lambda sample_id: (float(uncertainty[sample_id]), sample_id),
    )
    return ordered[:topk]


def _weighted_prototype(
    embeddings: Mapping[int, torch.Tensor],
    reference_ids: list[int],
    uncertainty: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor | None, float]:
    if not reference_ids:
        return None, 0.0
    refs = torch.stack([embeddings[sample_id].float() for sample_id in reference_ids])
    weights = torch.tensor(
        [1.0 / (float(uncertainty[sample_id]) + eps) for sample_id in reference_ids],
        dtype=refs.dtype,
    )
    weight_sum = float(weights.sum().item())
    if not math.isfinite(weight_sum) or weight_sum <= eps:
        return None, weight_sum
    prototype = (weights.unsqueeze(1) * refs).sum(dim=0) / weights.sum()
    if not torch.isfinite(prototype).all():
        return None, weight_sum
    return prototype, weight_sum


def _cosine_distance(left: torch.Tensor, right: torch.Tensor, eps: float) -> float:
    left_norm = torch.linalg.vector_norm(left)
    right_norm = torch.linalg.vector_norm(right)
    if float(left_norm.item()) <= eps or float(right_norm.item()) <= eps:
        return float("nan")
    similarity = torch.dot(left, right) / (left_norm * right_norm)
    return float((1.0 - similarity.clamp(-1.0, 1.0)).item())


def evaluate_m5_prototype_drift(
    episodes: Iterable[DynamicsEpisode],
    state_table,
    mid_snapshot: Mapping[int, torch.Tensor],
    late_snapshot: Mapping[int, torch.Tensor],
    is_observed_pos,
    bottom_neg_ids,
    prototype_topk: int = 12,
    distance_quantile: float = 0.90,
    filter_mode: str = "late_distance_and_drift",
    norm_epsilon: float = 1.0e-12,
    degeneracy_epsilon: float = 1.0e-12,
    weight_epsilon: float = 1.0e-12,
) -> tuple[set[int], dict]:
    
    if prototype_topk < 0:
        raise ValueError("prototype_topk must be non-negative")
    if not 0.0 <= distance_quantile <= 1.0:
        raise ValueError("distance_quantile must be in [0, 1]")
    if filter_mode not in {"late_distance", "late_distance_and_drift"}:
        raise ValueError(
            "filter_mode must be late_distance or late_distance_and_drift"
        )
    if min(norm_epsilon, degeneracy_epsilon, weight_epsilon) <= 0.0:
        raise ValueError("M5 prototype epsilon values must be positive")

    ids = sorted(state_table)
    if ids != list(range(len(ids))):
        raise ValueError("M5 prototype drift requires contiguous sample_id values")
    if set(mid_snapshot) != set(ids) or set(late_snapshot) != set(ids):
        raise ValueError("M5 prototype drift requires complete mid/late training snapshots")
    dimensions = {
        int(torch.as_tensor(mid_snapshot[sample_id]).numel()) for sample_id in ids
    } | {
        int(torch.as_tensor(late_snapshot[sample_id]).numel()) for sample_id in ids
    }
    if len(dimensions) != 1:
        raise ValueError("M5 prototype snapshots must share one embedding dimension")

    is_observed = torch.as_tensor(is_observed_pos, dtype=torch.bool).reshape(-1)
    if is_observed.numel() != len(ids):
        raise ValueError("is_observed_pos must contain one value per sample")
    negative_anchors = _validated_ids(bottom_neg_ids, len(ids), "bottom_neg_ids")
    if any(bool(is_observed[sample_id]) for sample_id in negative_anchors):
        raise ValueError("bottom_neg_ids must not contain observed positives")

    mid = {sample_id: torch.as_tensor(mid_snapshot[sample_id]).detach().cpu().float() for sample_id in ids}
    late = {sample_id: torch.as_tensor(late_snapshot[sample_id]).detach().cpu().float() for sample_id in ids}
    uncertainty = torch.tensor([
        1.0 - float(state_table[sample_id].pseudo_conf)
        if state_table[sample_id].pool_state == ACCEPTED else 1.0
        for sample_id in ids
    ]).clamp(0.0, 1.0)

    validity = {
        sample_id: _joint_embedding_valid(mid[sample_id], late[sample_id], norm_epsilon)
        for sample_id in ids
    }
    known = {
        1: [sample_id for sample_id in ids if bool(is_observed[sample_id])],
        0: list(negative_anchors),
    }
    accepted = {0: [], 1: []}
    for sample_id in ids:
        state = state_table[sample_id]
        if state.pool_state != ACCEPTED:
            continue
        if state.pseudo_y not in (0, 1):
            raise ValueError("accepted M5 states must contain a binary pseudo_y")
        accepted[state.pseudo_y].append(sample_id)

    reference_ids: dict[int, list[int]] = {}
    reference_diagnostics = {}
    for class_id in (0, 1):
        raw_topk = _lowest_uncertainty(accepted[class_id], uncertainty, prototype_topk)
        raw_references = sorted(set(known[class_id]) | set(raw_topk))
        finite_references = [
            sample_id for sample_id in raw_references
            if torch.isfinite(mid[sample_id]).all() and torch.isfinite(late[sample_id]).all()
        ]
        zero_references = [
            sample_id for sample_id in finite_references
            if float(torch.linalg.vector_norm(mid[sample_id]).item()) <= norm_epsilon
            or float(torch.linalg.vector_norm(late[sample_id]).item()) <= norm_epsilon
        ]

        valid_known = [sample_id for sample_id in known[class_id] if validity[sample_id][0]]
                                                                              
                                                                               
                                                         
        valid_topk = [
            sample_id for sample_id in raw_topk if validity[sample_id][0]
        ]
        reference_ids[class_id] = sorted(set(valid_known) | set(valid_topk))
        reference_diagnostics[class_id] = {
            "reference_count_before_filter": len(raw_references),
            "finite_reference_count": len(finite_references),
            "zero_reference_count": len(zero_references),
            "valid_reference_count": len(reference_ids[class_id]),
            "reference_ids": list(reference_ids[class_id]),
            "zero_reference_ids": zero_references,
        }

    candidates = sorted(
        list(episodes),
        key=lambda episode: (episode.sample_id, episode.episode_id),
    )
    candidate_sample_ids = [int(episode.sample_id) for episode in candidates]
    if len(candidate_sample_ids) != len(set(candidate_sample_ids)):
        raise ValueError("M5 prototype candidates must have unique active sample_id values")
    distances: dict[int, dict] = {}
    candidate_diagnostics: dict[int, dict] = {}
    class_candidate_ids = {0: [], 1: []}
    cosine_distances = {}
    actual_loo_count = {0: 0, 1: 0}
    candidate_in_reference_count = {0: 0, 1: 0}
    insufficient_reference_count = {0: 0, 1: 0}
    zero_candidate_count = {0: 0, 1: 0}

    for episode in candidates:
        sample_id = int(episode.sample_id)
        class_id = int(episode.pseudo_y)
        if class_id not in (0, 1):
            raise ValueError("M5 prototype candidates must have binary pseudo_y")
        if state_table[sample_id].pool_state != ACCEPTED:
            raise RuntimeError("M5 prototype candidate is not an accepted pseudo sample")
        if state_table[sample_id].pseudo_y != class_id:
            raise RuntimeError("M5 episode pseudo_y is not aligned to state_table")
        valid, invalid_reason = validity[sample_id]
        in_reference = sample_id in reference_ids[class_id]
        if in_reference:
            candidate_in_reference_count[class_id] += 1
        detail = {
            "sample_id": sample_id,
            "pseudo_y": class_id,
            "candidate_embedding_valid": bool(valid),
            "candidate_in_reference": bool(in_reference),
            "loo_applied": False,
            "self_weight_after_loo": None,
            "prototype_available": False,
            "skip_reason": invalid_reason,
        }
        if not valid:
            if invalid_reason in ("zero_mid_embedding", "zero_late_embedding"):
                zero_candidate_count[class_id] += 1
            candidate_diagnostics[sample_id] = detail
            continue

        loo_references = [
            reference_id for reference_id in reference_ids[class_id]
            if reference_id != sample_id
        ]
        if in_reference:
            actual_loo_count[class_id] += 1
            detail["loo_applied"] = True
        detail["self_weight_after_loo"] = 0.0
        detail["loo_reference_count"] = len(loo_references)
        if not loo_references:
            insufficient_reference_count[class_id] += 1
            detail["skip_reason"] = "insufficient_references"
            candidate_diagnostics[sample_id] = detail
            continue

        mid_prototype, mid_weight_sum = _weighted_prototype(
            mid, loo_references, uncertainty, weight_epsilon
        )
        late_prototype, late_weight_sum = _weighted_prototype(
            late, loo_references, uncertainty, weight_epsilon
        )
        detail["mid_weight_sum"] = mid_weight_sum
        detail["late_weight_sum"] = late_weight_sum
        if mid_prototype is None or late_prototype is None:
            detail["skip_reason"] = "invalid_prototype"
            candidate_diagnostics[sample_id] = detail
            continue
        if (
            float(torch.linalg.vector_norm(mid_prototype).item()) <= norm_epsilon
            or float(torch.linalg.vector_norm(late_prototype).item()) <= norm_epsilon
        ):
            detail["skip_reason"] = "invalid_prototype"
            candidate_diagnostics[sample_id] = detail
            continue

        d_mid = float(torch.linalg.vector_norm(mid[sample_id] - mid_prototype).item())
        d_late = float(torch.linalg.vector_norm(late[sample_id] - late_prototype).item())
        if not math.isfinite(d_mid) or not math.isfinite(d_late):
            detail["skip_reason"] = "invalid_prototype"
            candidate_diagnostics[sample_id] = detail
            continue
        delta_d = d_late - d_mid
        detail.update({
            "prototype_available": True,
            "skip_reason": None,
            "d_mid": d_mid,
            "d_late": d_late,
            "delta_d": delta_d,
            "embedding_norm_mid": float(torch.linalg.vector_norm(mid[sample_id]).item()),
            "embedding_norm_late": float(torch.linalg.vector_norm(late[sample_id]).item()),
            "prototype_norm_mid": float(torch.linalg.vector_norm(mid_prototype).item()),
            "prototype_norm_late": float(torch.linalg.vector_norm(late_prototype).item()),
            "prototype_anchor_count": len(loo_references),
            "joint_confidence": float(state_table[sample_id].pseudo_conf),
        })
        distances[sample_id] = dict(detail)
        candidate_diagnostics[sample_id] = detail
        class_candidate_ids[class_id].append(sample_id)
        cosine_distances[sample_id] = {
            "d_mid": _cosine_distance(mid[sample_id], mid_prototype, norm_epsilon),
            "d_late": _cosine_distance(late[sample_id], late_prototype, norm_epsilon),
        }
        cosine_distances[sample_id]["delta_d"] = (
            cosine_distances[sample_id]["d_late"]
            - cosine_distances[sample_id]["d_mid"]
        )

    thresholds: dict[int, float | None] = {0: None, 1: None}
    class_diagnostics = {}
    flagged: set[int] = set()
    for class_id in (0, 1):
        valid_ids = class_candidate_ids[class_id]
        values = torch.tensor([distances[sample_id]["d_late"] for sample_id in valid_ids])
        unique_count = int(torch.unique(values).numel()) if values.numel() else 0
        spread = (
            float((values.max() - values.min()).item()) if values.numel() else None
        )
        invalid_reason = None
        if len(valid_ids) < 2:
            invalid_reason = "insufficient_valid_candidates"
        elif spread is None or not math.isfinite(spread):
            invalid_reason = "nonfinite_distance_spread"
        elif unique_count <= 1 or spread <= degeneracy_epsilon:
            invalid_reason = "degenerate_distance_distribution"
        else:
            threshold = float(torch.quantile(values.float(), distance_quantile).item())
            if math.isfinite(threshold):
                thresholds[class_id] = threshold
            else:
                invalid_reason = "nonfinite_distance_threshold"

        threshold_tie_count = 0
        if thresholds[class_id] is not None:
            threshold_tie_count = sum(
                abs(distances[sample_id]["d_late"] - thresholds[class_id])
                <= degeneracy_epsilon
                for sample_id in valid_ids
            )
            for sample_id in valid_ids:
                late_distance_outlier = (
                    distances[sample_id]["d_late"] >= thresholds[class_id]
                )
                positive_drift = distances[sample_id]["delta_d"] > 0.0
                distances[sample_id]["late_distance_outlier"] = bool(
                    late_distance_outlier
                )
                distances[sample_id]["positive_drift"] = bool(positive_drift)
                if late_distance_outlier and (
                    filter_mode == "late_distance" or positive_drift
                ):
                    flagged.add(sample_id)
        else:
            for sample_id in valid_ids:
                distances[sample_id]["prototype_available"] = False
                distances[sample_id]["skip_reason"] = invalid_reason
                candidate_diagnostics[sample_id].update(distances[sample_id])

        class_diagnostics[class_id] = {
            **reference_diagnostics[class_id],
            "candidate_count": sum(episode.pseudo_y == class_id for episode in candidates),
            "zero_candidate_count": zero_candidate_count[class_id],
            "valid_candidate_count": len(valid_ids),
            "candidate_in_reference_count": candidate_in_reference_count[class_id],
            "actual_loo_count": actual_loo_count[class_id],
            "insufficient_reference_count": insufficient_reference_count[class_id],
            "distance_unique_count": unique_count,
            "distance_spread": spread,
            "distance_threshold": thresholds[class_id],
            "distance_threshold_tie_count": threshold_tie_count,
            "prototype_available": thresholds[class_id] is not None,
            "prototype_invalid_reason": invalid_reason,
            "prototype_mee_count": sum(sample_id in flagged for sample_id in valid_ids),
        }

    if any(
        detail.get("candidate_in_reference")
        and detail.get("loo_applied")
        and detail.get("self_weight_after_loo") != 0.0
        for detail in candidate_diagnostics.values()
    ):
        raise RuntimeError("M5 leave-one-out retained non-zero self weight")

    return flagged, {
        "eligible": len(candidates),
        "thresholds": thresholds,
        "distances": distances,
        "candidate_details": candidate_diagnostics,
        "class_diagnostics": class_diagnostics,
        "reference_ids": reference_ids,
        "sample_id_alignment_checked": True,
        "self_inclusion_after_loo": 0,
        "actual_loo_count": sum(actual_loo_count.values()),
        "all_values_finite": all(
            math.isfinite(value)
            for distance in distances.values()
            for value in (distance["d_mid"], distance["d_late"], distance["delta_d"])
        ),
        "skipped_classes": [
            class_id for class_id in (0, 1)
            if thresholds[class_id] is None
        ],
        "cosine_diagnostic_only": cosine_distances,
        "distance_metric": "euclidean",
        "filter_mode": filter_mode,
        "cosine_training_enabled": False,
    }


__all__ = ["evaluate_m5_prototype_drift"]
