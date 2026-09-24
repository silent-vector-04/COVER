import warnings
from collections.abc import Mapping

import torch

from .state import ACCEPTED, SampleState


def _validate_embeddings_and_uncertainty(
    embeddings: torch.Tensor,
    u_joint: torch.Tensor,
) -> None:
    if embeddings.ndim != 2 or embeddings.size(0) == 0:
        raise ValueError("embeddings must have shape [num_samples, dimension]")
    if not embeddings.is_floating_point():
        raise TypeError("embeddings must be a floating-point tensor")
    if u_joint.ndim != 1 or u_joint.numel() != embeddings.size(0):
        raise ValueError("u_joint must contain one value per embedding")
    if not u_joint.is_floating_point():
        raise TypeError("u_joint must be a floating-point tensor")
    if not torch.isfinite(embeddings).all() or not torch.isfinite(u_joint).all():
        raise ValueError("embeddings and u_joint must contain only finite values")
    if torch.any(u_joint < 0):
        raise ValueError("u_joint must be non-negative")


def _state_map(sample_states, num_samples: int) -> dict:
    if isinstance(sample_states, Mapping):
        states = dict(sample_states)
    else:
        states = {state.sample_id: state for state in sample_states}
    if set(states) != set(range(num_samples)):
        raise ValueError("sample_states must cover sample_id 0..N-1 exactly")
    if not all(isinstance(state, SampleState) for state in states.values()):
        raise TypeError("sample_states must contain SampleState values")
    if any(int(sample_id) != int(state.sample_id) for sample_id, state in states.items()):
        raise ValueError("sample-state keys must match state.sample_id")
    return states


def _as_train_mask(train_mask, num_samples: int, device) -> torch.Tensor:
    if train_mask is None:
        return torch.ones(num_samples, dtype=torch.bool, device=device)
    train_mask = torch.as_tensor(train_mask, device=device, dtype=torch.bool)
    if train_mask.ndim != 1 or train_mask.numel() != num_samples:
        raise ValueError("train_mask must contain one value per sample")
    return train_mask


def _validated_ids(ids, num_samples: int, device, name: str) -> torch.Tensor:
    ids = torch.as_tensor(ids, device=device, dtype=torch.long).reshape(-1)
    if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= num_samples):
        raise ValueError(f"{name} contains an invalid sample_id")
    return torch.unique(ids, sorted=True)


def _lowest_uncertainty_ids(
    ids: torch.Tensor,
    u_joint: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    if ids.numel() == 0 or topk == 0:
        return ids[:0]
    order = torch.argsort(u_joint[ids], stable=True)
    return ids[order[:topk]]


def _build_one_prototype(
    embeddings: torch.Tensor,
    u_joint: torch.Tensor,
    representative_ids: torch.Tensor,
    fallback_ids: torch.Tensor,
    class_name: str,
    eps: float,
):
    if representative_ids.numel() > 0:
        weights = 1.0 / (u_joint[representative_ids] + eps)
        return (
            weights.unsqueeze(1) * embeddings[representative_ids]
        ).sum(dim=0) / weights.sum().clamp_min(eps)
    if fallback_ids.numel() > 0:
        return embeddings[fallback_ids].mean(dim=0)

    warnings.warn(
        f"No training references are available for the {class_name} prototype; "
        "that class prototype check is disabled.",
        UserWarning,
        stacklevel=2,
    )
    return None


def build_class_prototypes(
    embeddings: torch.Tensor,
    sample_states,
    u_joint: torch.Tensor,
    is_observed_pos: torch.Tensor,
    bottom_neg_ids,
    prototype_topk: int = 12,
    eps: float = 1e-12,
    train_mask: torch.Tensor = None,
) -> dict:
    """Build inverse-uncertainty weighted binary prototypes from training data."""
    _validate_embeddings_and_uncertainty(embeddings, u_joint)
    if prototype_topk < 0:
        raise ValueError("prototype_topk must be non-negative")
    if eps <= 0:
        raise ValueError("eps must be positive")

    num_samples = embeddings.size(0)
    device = embeddings.device
    u_joint = u_joint.to(device=device, dtype=embeddings.dtype)
    states = _state_map(sample_states, num_samples)
    train_mask = _as_train_mask(train_mask, num_samples, device)
    is_observed_pos = torch.as_tensor(
        is_observed_pos,
        device=device,
        dtype=torch.bool,
    )
    if is_observed_pos.ndim != 1 or is_observed_pos.numel() != num_samples:
        raise ValueError("is_observed_pos must contain one value per sample")

    known_positive_ids = torch.nonzero(
        is_observed_pos & train_mask,
        as_tuple=False,
    ).flatten()
    known_negative_ids = _validated_ids(
        bottom_neg_ids,
        num_samples,
        device,
        "bottom_neg_ids",
    )
    if known_negative_ids.numel() and not torch.all(train_mask[known_negative_ids]):
        raise ValueError("bottom_neg_ids must contain training samples only")
    if known_negative_ids.numel() and torch.any(is_observed_pos[known_negative_ids]):
        raise ValueError("bottom_neg_ids must not contain observed positives")

    accepted_positive_ids = []
    accepted_negative_ids = []
    for sample_id in range(num_samples):
        state = states[sample_id]
        if not bool(train_mask[sample_id]) or state.pool_state != ACCEPTED:
            continue
        if state.pseudo_y == 1:
            accepted_positive_ids.append(sample_id)
        elif state.pseudo_y == 0:
            accepted_negative_ids.append(sample_id)
        else:
            raise ValueError("accepted states must have a binary pseudo_y")

    accepted_positive_ids = _validated_ids(
        accepted_positive_ids,
        num_samples,
        device,
        "accepted positive ids",
    )
    accepted_negative_ids = _validated_ids(
        accepted_negative_ids,
        num_samples,
        device,
        "accepted negative ids",
    )
    accepted_positive_ids = _lowest_uncertainty_ids(
        accepted_positive_ids,
        u_joint,
        prototype_topk,
    )
    accepted_negative_ids = _lowest_uncertainty_ids(
        accepted_negative_ids,
        u_joint,
        prototype_topk,
    )

    positive_representatives = torch.unique(
        torch.cat([known_positive_ids, accepted_positive_ids]),
        sorted=True,
    )
    negative_representatives = torch.unique(
        torch.cat([known_negative_ids, accepted_negative_ids]),
        sorted=True,
    )
    positive_prototype = _build_one_prototype(
        embeddings,
        u_joint,
        positive_representatives,
        known_positive_ids,
        "positive",
        eps,
    )
    negative_prototype = _build_one_prototype(
        embeddings,
        u_joint,
        negative_representatives,
        known_negative_ids,
        "negative",
        eps,
    )
    return {
        "prototypes": {0: negative_prototype, 1: positive_prototype},
        "representative_ids": {
            0: negative_representatives,
            1: positive_representatives,
        },
        "known_ids": {0: known_negative_ids, 1: known_positive_ids},
    }


def _candidate_mask(candidate_samples, num_samples: int, device) -> torch.Tensor:
    candidate_samples = torch.as_tensor(candidate_samples, device=device)
    if candidate_samples.dtype == torch.bool:
        if candidate_samples.ndim != 1 or candidate_samples.numel() != num_samples:
            raise ValueError("candidate mask must contain one value per sample")
        return candidate_samples

    candidate_ids = candidate_samples.to(dtype=torch.long).reshape(-1)
    if candidate_ids.numel() and (
        int(candidate_ids.min()) < 0 or int(candidate_ids.max()) >= num_samples
    ):
        raise ValueError("candidate ids contain an invalid sample_id")
    mask = torch.zeros(num_samples, dtype=torch.bool, device=device)
    mask[candidate_ids] = True
    return mask


def verify_prototype_agreement(
    embeddings: torch.Tensor,
    candidate_samples,
    y_joint: torch.Tensor,
    prototype_data: dict,
    distance_quantile: float = 0.90,
    train_mask: torch.Tensor = None,
) -> torch.Tensor:
    if embeddings.ndim != 2 or embeddings.size(0) == 0:
        raise ValueError("embeddings must have shape [num_samples, dimension]")
    if not embeddings.is_floating_point() or not torch.isfinite(embeddings).all():
        raise ValueError("embeddings must be a finite floating-point tensor")
    if not 0.0 <= distance_quantile <= 1.0:
        raise ValueError("distance_quantile must be in [0, 1]")

    num_samples = embeddings.size(0)
    device = embeddings.device
    y_joint = torch.as_tensor(y_joint, device=device, dtype=torch.long)
    if y_joint.ndim != 1 or y_joint.numel() != num_samples:
        raise ValueError("y_joint must contain one label per sample")
    if torch.any((y_joint < 0) | (y_joint > 1)):
        raise ValueError("prototype verification expects binary labels")

    candidates = _candidate_mask(candidate_samples, num_samples, device)
    train_mask = _as_train_mask(train_mask, num_samples, device)
    candidates &= train_mask
    passed = torch.zeros(num_samples, dtype=torch.bool, device=device)
    if not candidates.any():
        return passed

    if "prototypes" not in prototype_data or "representative_ids" not in prototype_data:
        raise KeyError("prototype_data is missing prototypes or representative_ids")
    prototypes = prototype_data["prototypes"]
    representative_ids = prototype_data["representative_ids"]

    converted_prototypes = {}
    for class_id in (0, 1):
        prototype = prototypes.get(class_id)
        converted_prototypes[class_id] = (
            None
            if prototype is None
            else torch.as_tensor(
                prototype,
                device=device,
                dtype=embeddings.dtype,
            ).reshape(-1)
        )
        if (
            converted_prototypes[class_id] is not None
            and converted_prototypes[class_id].numel() != embeddings.size(1)
        ):
            raise ValueError("prototype dimension does not match embeddings")

    for class_id in (0, 1):
        class_candidates = candidates & (y_joint == class_id)
        if not class_candidates.any():
            continue
        target_prototype = converted_prototypes[class_id]
        if target_prototype is None:
            passed[class_candidates] = True
            continue

        other_prototype = converted_prototypes[1 - class_id]
        target_ids = torch.nonzero(class_candidates, as_tuple=False).flatten()
        target_distances = torch.linalg.vector_norm(
            embeddings[target_ids] - target_prototype,
            ord=2,
            dim=1,
        )

        if other_prototype is None:
            nearest_agreement = torch.ones_like(target_distances, dtype=torch.bool)
        else:
            other_distances = torch.linalg.vector_norm(
                embeddings[target_ids] - other_prototype,
                ord=2,
                dim=1,
            )
            if class_id == 0:
                class_distances = torch.stack(
                    [target_distances, other_distances],
                    dim=1,
                )
            else:
                class_distances = torch.stack(
                    [other_distances, target_distances],
                    dim=1,
                )
            nearest_agreement = class_distances.argmin(dim=1) == class_id

        references = _validated_ids(
            representative_ids.get(class_id, []),
            num_samples,
            device,
            f"class {class_id} representative ids",
        )
        if references.numel() == 0:
            distance_pass = torch.ones_like(nearest_agreement)
        else:
            if not torch.all(train_mask[references]):
                raise ValueError("prototype references must contain training samples only")
            reference_distances = torch.linalg.vector_norm(
                embeddings[references] - target_prototype,
                ord=2,
                dim=1,
            )
            threshold = torch.quantile(reference_distances, distance_quantile)
            distance_pass = target_distances <= threshold

        passed[target_ids] = nearest_agreement & distance_pass
    return passed


__all__ = [
    "build_class_prototypes",
    "verify_prototype_agreement",
]
