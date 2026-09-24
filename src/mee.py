

from __future__ import annotations

import math
from typing import Iterable

import torch

from .m5_audit import (
    finite_difference_gradient_audit,
    measure_input_gradient,
    select_gradient_audit_measurements,
)
from .m5_prototype import evaluate_m5_prototype_drift
from .records import DynamicsEpisode
from .state import ACCEPTED, COOLDOWN, UNLABELED


def _quantile(values: torch.Tensor, q: float) -> float:
    if values.numel() == 0:
        return float("nan")
    return float(torch.quantile(values.float(), q).item())


def _latest(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(values[-1])


def select_d_prime(
    episodes: Iterable[DynamicsEpisode],
    epochs: int,
    gamma: float = 1.5,
) -> tuple[list[DynamicsEpisode], dict]:
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
        raise ValueError("epochs must be a positive integer")
    if not math.isfinite(float(gamma)) or float(gamma) < 1.0:
        raise ValueError("M5 gamma must be finite and >= 1")
    usable = [
        episode for episode in episodes
        if episode.loss_history and episode.confidence_history and episode.prediction_history
    ]
    learning_time_available = [
        episode for episode in usable if episode.learning_time is not None
    ]
    early_end = max(2, round(0.10 * epochs))
    early_samples = sorted(
        (
            episode for episode in learning_time_available
            if int(episode.learning_time) <= early_end
        ),
        key=lambda episode: (
            int(episode.learning_time), int(episode.sample_id), int(episode.episode_id)
        ),
    )
    candidate_count = int(math.ceil(len(early_samples) / float(gamma)))
    selected = early_samples[:candidate_count]
    return selected, {
        "early_end": early_end,
        "learning_time_available_count": len(learning_time_available),
        "lt_le_early_end_count": len(early_samples),
        "d_prime_count": len(selected),
                                                       
        "eligible": len(early_samples),
        "d_prime": len(selected),
        "gamma": float(gamma),
    }


def _single_graph_gradient_norm(model, graph, pseudo_y: int, device) -> tuple[float, str]:
    measurement = measure_input_gradient(model, graph, pseudo_y, device)
    return measurement.normalized_gradient_norm, measurement.gradient_source


def _gate_counts(details: dict[int, dict]) -> dict:
    requested = {
        "loss_only": lambda row: row["high_loss"],
        "confidence_only": lambda row: row["high_confidence"],
        "gradient_only": lambda row: row["low_gradient"],
        "mismatch_only": lambda row: row["prediction_mismatch"],
        "loss_conf": lambda row: row["high_loss"] and row["high_confidence"],
        "loss_grad": lambda row: row["high_loss"] and row["low_gradient"],
        "conf_grad": lambda row: row["high_confidence"] and row["low_gradient"],
        "loss_conf_grad": lambda row: row["paper_original_3gate_raw"],
        "loss_conf_grad_mismatch": lambda row: row["paper_graph_adapted_raw"],
    }
    counts = {name: sum(bool(predicate(row)) for row in details.values()) for name, predicate in requested.items()}
    denominator = len(details)
    rates = {
        name: (float(value / denominator) if denominator else 0.0)
        for name, value in counts.items()
    }
    return {"counts": counts, "rates": rates}


def paper_mee(
    model,
    graphs_by_id: dict[int, object],
    episodes: Iterable[DynamicsEpisode],
    device,
    *,
    epochs: int = 100,
    gamma: float = 1.5,
    loss_quantile: float = 0.90,
    confidence_quantile: float = 0.80,
    gradient_quantile: float = 0.20,
    constant_epsilon: float = 1.0e-12,
    finite_difference_epsilons=(1.0e-2, 1.0e-3),
    finite_difference_absolute_tolerance: float = 1.0e-4,
    finite_difference_relative_tolerance: float = 5.0e-2,
    finite_difference_denominator_floor: float = 1.0e-8,
) -> tuple[set[int], dict]:
    for name, value in (
        ("loss_quantile", loss_quantile),
        ("confidence_quantile", confidence_quantile),
        ("gradient_quantile", gradient_quantile),
    ):
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if constant_epsilon <= 0.0:
        raise ValueError("constant_epsilon must be positive")

    selected, selection = select_d_prime(episodes, epochs=epochs, gamma=gamma)
    if not selected:
        return set(), {
            **selection,
            "thresholds": None,
            "threshold_tie_counts": {"loss": 0, "confidence": 0, "gradient": 0},
            "gradient_sources": {},
            "gradient_gate_informative": False,
            "gradient_spread": None,
            "gradient_audits": [],
            "gradient_audit_status": "no_d_prime",
            "gradient_audit_passed": None,
            "invalid_reason": "no_d_prime",
            "paper_original_3gate_ids": [],
            "paper_graph_adapted_ids": [],
            "raw_paper_original_3gate_ids": [],
            "raw_paper_graph_adapted_ids": [],
            "prediction_mismatch_semantics": (
                "graph-task adaptation; not an original Early Cutting gate"
            ),
            "condition_counts": {
                "high_loss": 0,
                "high_confidence": 0,
                "low_gradient": 0,
                "prediction_mismatch": 0,
                "all_conditions": 0,
            },
            "gate_audit": _gate_counts({}),
            "details": {},
        }

    measurements = []
    gradient_sources = {}
    for episode in selected:
        if episode.sample_id not in graphs_by_id:
            raise KeyError(f"M5 gradient graph is missing sample_id={episode.sample_id}")
        measurement = measure_input_gradient(
            model, graphs_by_id[episode.sample_id], episode.pseudo_y, device
        )
        measurements.append(measurement)
        episode.gradient_norm = measurement.normalized_gradient_norm
        episode.gradient_source = measurement.gradient_source
        episode.gradient_diagnostics = measurement.as_diagnostic()
        gradient_sources[measurement.gradient_source] = (
            gradient_sources.get(measurement.gradient_source, 0) + 1
        )

    losses = torch.tensor([_latest(episode.loss_history) for episode in selected])
    confidences = torch.tensor([_latest(episode.confidence_history) for episode in selected])
    gradients = torch.tensor([
        float(episode.gradient_norm) for episode in selected
    ])
    thresholds = {
        "loss_q90": _quantile(losses, float(loss_quantile)),
        "confidence_q80": _quantile(confidences, float(confidence_quantile)),
        "gradient_q20": _quantile(gradients, float(gradient_quantile)),
    }
    if not all(math.isfinite(value) for value in thresholds.values()):
        raise RuntimeError("M5 paper thresholds contain NaN or Inf")
    gradient_spread = float((gradients.max() - gradients.min()).item())
    gradient_gate_informative = bool(
        gradients.numel() >= 2 and gradient_spread > constant_epsilon
    )
    tie_counts = {
        "loss": int((torch.abs(losses - thresholds["loss_q90"]) <= constant_epsilon).sum().item()),
        "confidence": int((torch.abs(confidences - thresholds["confidence_q80"]) <= constant_epsilon).sum().item()),
        "gradient": int((torch.abs(gradients - thresholds["gradient_q20"]) <= constant_epsilon).sum().item()),
    }

    details = {}
    measurement_by_sample = {item.sample_id: item for item in measurements}
    for episode in selected:
        high_loss = _latest(episode.loss_history) >= thresholds["loss_q90"]
        high_confidence = _latest(episode.confidence_history) >= thresholds["confidence_q80"]
        low_gradient = float(episode.gradient_norm) <= thresholds["gradient_q20"]
        mismatch = int(episode.prediction_history[-1]) != int(episode.pseudo_y)
        original_raw = bool(high_loss and high_confidence and low_gradient)
        adapted_raw = bool(original_raw and mismatch)
        details[episode.sample_id] = {
            "in_d_prime": True,
            "high_loss": bool(high_loss),
            "high_confidence": bool(high_confidence),
            "low_gradient": bool(low_gradient),
            "prediction_mismatch": bool(mismatch),
            "paper_original_3gate_raw": original_raw,
            "paper_graph_adapted_raw": adapted_raw,
            "paper_original_3gate": bool(original_raw and gradient_gate_informative),
            "paper_graph_adapted": bool(adapted_raw and gradient_gate_informative),
            "gradient_gate_informative": gradient_gate_informative,
            "invalid_reason": (
                None if gradient_gate_informative
                else "constant_gradient_distribution"
            ),
            "gradient": measurement_by_sample[episode.sample_id].as_diagnostic(),
        }

    raw_original_ids = {
        sample_id for sample_id, detail in details.items()
        if detail["paper_original_3gate_raw"]
    }
    raw_adapted_ids = {
        sample_id for sample_id, detail in details.items()
        if detail["paper_graph_adapted_raw"]
    }
    original_ids = {
        sample_id for sample_id, detail in details.items()
        if detail["paper_original_3gate"]
    }
    adapted_ids = {
        sample_id for sample_id, detail in details.items()
        if detail["paper_graph_adapted"]
    }

    audits = []
    for role, measurement in zip(
        ("lowest_gradient", "median_gradient", "highest_gradient"),
        select_gradient_audit_measurements(measurements),
    ):
        audit = finite_difference_gradient_audit(
            model=model,
            graph=graphs_by_id[measurement.sample_id],
            measurement=measurement,
            device=device,
            epsilons=finite_difference_epsilons,
            absolute_tolerance=finite_difference_absolute_tolerance,
            relative_tolerance=finite_difference_relative_tolerance,
            denominator_floor=finite_difference_denominator_floor,
        )
        audit["selection_role"] = role
        audits.append(audit)
    audit_passed = bool(audits) and all(audit["audit_passed"] for audit in audits)

    gate_audit = _gate_counts(details)
    return adapted_ids, {
        **selection,
        "thresholds": thresholds,
        "threshold_tie_counts": tie_counts,
        "gradient_sources": gradient_sources,
        "gradient_gate_informative": gradient_gate_informative,
        "gradient_spread": gradient_spread,
        "gradient_constant_epsilon": float(constant_epsilon),
        "invalid_reason": (
            None if gradient_gate_informative
            else "constant_gradient_distribution"
        ),
        "gradient_audits": audits,
        "gradient_audit_status": "passed" if audit_passed else "failed",
        "gradient_audit_passed": audit_passed,
        "paper_original_3gate_ids": sorted(original_ids),
        "paper_graph_adapted_ids": sorted(adapted_ids),
        "raw_paper_original_3gate_ids": sorted(raw_original_ids),
        "raw_paper_graph_adapted_ids": sorted(raw_adapted_ids),
        "paper_original_3gate_training_enabled": False,
        "paper_rule_name": "paper_graph_adapted",
        "prediction_mismatch_semantics": "graph-task adaptation; not an original Early Cutting gate",
        "condition_counts": {
            "high_loss": gate_audit["counts"]["loss_only"],
            "high_confidence": gate_audit["counts"]["confidence_only"],
            "low_gradient": gate_audit["counts"]["gradient_only"],
            "prediction_mismatch": gate_audit["counts"]["mismatch_only"],
            "all_conditions": len(adapted_ids),
        },
        "gate_audit": gate_audit,
        "details": details,
    }


def prototype_drift_mee(
    episodes: Iterable[DynamicsEpisode],
    state_table,
    original_graphs,
    prototype_topk: int,
    mid_snapshot: dict[int, torch.Tensor] | None = None,
    late_snapshot: dict[int, torch.Tensor] | None = None,
    bottom_neg_ids=None,
    *,
    distance_quantile: float = 0.90,
    filter_mode: str = "late_distance_and_drift",
    norm_epsilon: float = 1.0e-12,
    degeneracy_epsilon: float = 1.0e-12,
) -> tuple[set[int], dict]:
    episode_list = list(episodes)
                                                                              
                                                                            
                                                                   
    candidates = episode_list
    if not candidates:
        empty_class = {
            class_id: {
                "reference_count_before_filter": 0,
                "finite_reference_count": 0,
                "zero_reference_count": 0,
                "valid_reference_count": 0,
                "reference_ids": [],
                "zero_reference_ids": [],
                "candidate_count": 0,
                "zero_candidate_count": 0,
                "valid_candidate_count": 0,
                "candidate_in_reference_count": 0,
                "actual_loo_count": 0,
                "insufficient_reference_count": 0,
                "distance_unique_count": 0,
                "distance_spread": None,
                "distance_threshold": None,
                "distance_threshold_tie_count": 0,
                "prototype_available": False,
                "prototype_invalid_reason": "no_accepted_candidates",
                "prototype_mee_count": 0,
            }
            for class_id in (0, 1)
        }
        return set(), {
            "eligible": 0,
            "thresholds": {0: None, 1: None},
            "distances": {},
            "candidate_details": {},
            "class_diagnostics": empty_class,
            "self_inclusion_after_loo": 0,
            "actual_loo_count": 0,
            "skipped_classes": [0, 1],
            "all_values_finite": True,
            "cosine_diagnostic_only": {},
            "distance_metric": "euclidean",
            "filter_mode": filter_mode,
            "cosine_training_enabled": False,
        }
    ids = sorted(state_table)
    if mid_snapshot is None:
        mid_snapshot = {
            episode.sample_id: episode.mid_embedding for episode in candidates
        }
    if late_snapshot is None:
        late_snapshot = {
            episode.sample_id: episode.late_embedding for episode in candidates
        }
    if set(mid_snapshot) != set(ids) or set(late_snapshot) != set(ids):
        raise ValueError("M5 prototype drift requires full training-only mid/late snapshots")

    graphs = sorted(original_graphs, key=lambda graph: int(graph.sample_id))
    if [int(graph.sample_id) for graph in graphs] != ids:
        raise ValueError("M5 prototype graph/sample_id alignment failed")
    is_observed = [
        bool(getattr(graph, "is_observed_pos", state_table[int(graph.sample_id)].pu_y == 1))
        for graph in graphs
    ]
    if bottom_neg_ids is None:
        bottom_neg_ids = [
            sample_id for sample_id in ids
            if state_table[sample_id].pool_state == ACCEPTED
            and state_table[sample_id].pseudo_y == 0
        ]
    return evaluate_m5_prototype_drift(
        candidates,
        state_table,
        mid_snapshot,
        late_snapshot,
        is_observed,
        bottom_neg_ids,
        prototype_topk=prototype_topk,
        distance_quantile=distance_quantile,
        filter_mode=filter_mode,
        norm_epsilon=norm_epsilon,
        degeneracy_epsilon=degeneracy_epsilon,
    )


def combine_mee_flags(paper_flags: set[int], prototype_flags: set[int], rule: str) -> set[int]:
    if rule == "paper":
        return set(paper_flags)
    if rule == "prototype":
        return set(prototype_flags)
    if rule == "intersection":
        return set(paper_flags) & set(prototype_flags)
    if rule == "union":
        return set(paper_flags) | set(prototype_flags)
    raise ValueError("MEE rule must be paper, prototype, intersection, or union")


def build_three_stage_removal_sets(
    paper_graph_adapted_ids: Iterable[int],
    valid_prototype_ids: Iterable[int],
) -> dict[str, set[int]]:
    """Return the only four removal sets allowed by the fixed matrix."""
    paper = {int(sample_id) for sample_id in paper_graph_adapted_ids}
    prototype = {int(sample_id) for sample_id in valid_prototype_ids}
    return {
        "e4_no_mee": set(),
        "e5_paper": paper,
        "e6_prototype": prototype,
        "e7_intersection": paper & prototype,
    }


def release_expired_cooldowns(state_table, current_round: int) -> list[int]:
    """Release at round start when ``current_round >= cooldown_until``."""
    released = []
    for sample_id, state in state_table.items():
        if state.pool_state != COOLDOWN:
            continue
        if state.pu_y == 1:
            raise RuntimeError("observed positive cannot be in M5 cooldown")
        if current_round >= state.cooldown_until:
            state.pool_state = UNLABELED
            state.cooldown_until = -1
            state.accepted_episode = -1
            released.append(sample_id)
    return released


def move_to_cooldown(state_table, flagged_ids: Iterable[int], current_round: int) -> list[int]:
    """Purify only accepted pseudo samples, preserving graphs and PU labels."""
    moved = []
    for sample_id in sorted({int(sample_id) for sample_id in flagged_ids}):
        state = state_table[sample_id]
        if state.pu_y == 1:
            continue
        if state.pool_state != ACCEPTED:
            continue
        state.pseudo_y = -1
        state.pseudo_conf = 0.0
        state.pseudo_round = -1
        state.pool_state = COOLDOWN
        state.cooldown_until = int(current_round) + 1
        state.accepted_episode = -1
        moved.append(sample_id)
    return moved


__all__ = [
    "_quantile",
    "_single_graph_gradient_norm",
    "build_three_stage_removal_sets",
    "combine_mee_flags",
    "move_to_cooldown",
    "paper_mee",
    "prototype_drift_mee",
    "release_expired_cooldowns",
    "select_d_prime",
]
