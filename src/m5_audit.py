
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch


def _update_tensor_hash(digest, name: str, tensor: torch.Tensor) -> None:
    value = tensor.detach().cpu().contiguous()
    digest.update(name.encode("utf-8"))
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(json.dumps(list(value.shape)).encode("ascii"))
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())


def canonical_named_tensors_hash(named_tensors: Iterable[tuple[str, torch.Tensor]]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(named_tensors, key=lambda item: item[0]):
        _update_tensor_hash(digest, name, tensor)
    return digest.hexdigest()


def canonical_model_hash(model) -> str:
    return canonical_named_tensors_hash(model.state_dict().items())


def canonical_state_table_hash(state_table) -> str:
    rows = [asdict(state_table[sample_id]) for sample_id in sorted(state_table)]
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_config_hash(mapping: dict) -> str:
    payload = json.dumps(mapping, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical_object(value):
    
    if torch.is_tensor(value):
        tensor = value.detach().cpu().contiguous()
        digest = hashlib.sha256(
            tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        return {
            "__tensor__": True,
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "sha256": digest,
        }
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return {
            "__ndarray__": True,
            "dtype": str(array.dtype),
            "shape": list(array.shape),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        }
    if is_dataclass(value):
        return _canonical_object(asdict(value))
    if isinstance(value, dict):
        return {
            str(key): _canonical_object(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_object(item) for item in value]
    if isinstance(value, set):
        return sorted((_canonical_object(item) for item in value), key=repr)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def canonical_object_hash(value) -> str:
    payload = json.dumps(
        _canonical_object(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_rng_state(data_loader_generator: torch.Generator | None = None) -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "data_loader_generator": (
            None if data_loader_generator is None else data_loader_generator.get_state()
        ),
    }
    return state


def restore_rng_state(state: dict, data_loader_generator: torch.Generator | None = None) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if data_loader_generator is not None and state.get("data_loader_generator") is not None:
        data_loader_generator.set_state(state["data_loader_generator"])


@dataclass
class GradientMeasurement:
    sample_id: int
    pseudo_y: int
    gradient_source: str
    gradient_status: str
    num_nodes: int
    raw_gradient_norm: float
    normalized_gradient_norm: float
    gradient_shape: list[int]
    gradient_is_finite: bool
    gradient_is_exact_zero: bool
    parameter_value_unchanged: bool
    parameter_grad_unchanged: bool
    model_mode_restored: bool
    gradient_exception: str | None
    gradient: torch.Tensor

    def as_diagnostic(self) -> dict:
        row = asdict(self)
        row.pop("gradient")
        return row


def _grads_equal(before, parameters) -> bool:
    for expected, parameter in zip(before, parameters):
        if expected is None:
            if parameter.grad is not None:
                return False
        elif parameter.grad is None or not torch.equal(expected, parameter.grad):
            return False
    return True


def measure_input_gradient(model, graph, pseudo_y: int, device) -> GradientMeasurement:
    
    sample_id = int(getattr(graph, "sample_id", -1))
    was_training = bool(model.training)
    parameters = list(model.parameters())
    requires_grad = [parameter.requires_grad for parameter in parameters]
    parameter_grads = [
        None if parameter.grad is None else parameter.grad.detach().clone()
        for parameter in parameters
    ]
    parameter_hash_before = canonical_model_hash(model)
    measurement = None
    try:
        model.eval()
        for parameter in parameters:
            parameter.requires_grad_(False)
        batch = Batch.from_data_list([graph.clone()]).to(device)
        if not hasattr(batch, "x") or batch.x is None:
            raise TypeError("M5 input-gradient target requires graph.x")
        if not batch.x.is_floating_point():
            raise TypeError("M5 input-gradient target requires floating-point graph.x")
        num_nodes = int(batch.num_nodes)
        if num_nodes <= 0:
            raise ValueError("M5 input-gradient target requires at least one node")
        with torch.enable_grad():
            x = batch.x.clone().detach().requires_grad_(True)
            logits = model(x, batch.edge_index, batch.batch)
            target = torch.tensor([int(pseudo_y)], dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, target)
            gradient = torch.autograd.grad(
                loss,
                x,
                allow_unused=False,
                create_graph=False,
                retain_graph=False,
            )[0]
        if gradient.shape != x.shape:
            raise RuntimeError("M5 input gradient shape does not match graph.x")
        if not torch.isfinite(gradient).all():
            raise RuntimeError("M5 input gradient contains NaN or Inf")
        gradient_cpu = gradient.detach().cpu().clone()
        raw_norm = float(torch.linalg.vector_norm(gradient_cpu).item())
        normalized_norm = raw_norm / math.sqrt(num_nodes)
        measurement = GradientMeasurement(
            sample_id=sample_id,
            pseudo_y=int(pseudo_y),
            gradient_source="input_gradient",
            gradient_status="ok",
            num_nodes=num_nodes,
            raw_gradient_norm=raw_norm,
            normalized_gradient_norm=normalized_norm,
            gradient_shape=list(gradient_cpu.shape),
            gradient_is_finite=True,
            gradient_is_exact_zero=raw_norm == 0.0,
            parameter_value_unchanged=False,
            parameter_grad_unchanged=False,
            model_mode_restored=False,
            gradient_exception=None,
            gradient=gradient_cpu,
        )
    finally:
        for parameter, required, grad in zip(parameters, requires_grad, parameter_grads):
            parameter.requires_grad_(required)
            parameter.grad = grad
        model.train(was_training)

    if measurement is None:
        raise RuntimeError("M5 input-gradient measurement did not complete")
    measurement.parameter_value_unchanged = canonical_model_hash(model) == parameter_hash_before
    measurement.parameter_grad_unchanged = _grads_equal(parameter_grads, parameters)
    measurement.model_mode_restored = bool(model.training) == was_training
    if not (
        measurement.parameter_value_unchanged
        and measurement.parameter_grad_unchanged
        and measurement.model_mode_restored
    ):
        raise RuntimeError("M5 input-gradient measurement changed model state")
    return measurement


def _loss_for_x(model, batch, x: torch.Tensor, pseudo_y: int) -> torch.Tensor:
    logits = model(x, batch.edge_index, batch.batch)
    target = torch.tensor([int(pseudo_y)], dtype=torch.long, device=x.device)
    return F.cross_entropy(logits, target)


def finite_difference_gradient_audit(
    model,
    graph,
    measurement: GradientMeasurement,
    device,
    epsilons=(1.0e-2, 1.0e-3),
    absolute_tolerance: float = 1.0e-4,
    relative_tolerance: float = 5.0e-2,
    denominator_floor: float = 1.0e-8,
) -> dict:
    
    was_training = bool(model.training)
    parameter_hash_before = canonical_model_hash(model)
    try:
        model.eval()
        batch = Batch.from_data_list([graph.clone()]).to(device)
        x = batch.x.clone().detach()
        gradient = measurement.gradient.to(device=device, dtype=x.dtype)
        raw_norm = torch.linalg.vector_norm(gradient)
        if float(raw_norm.item()) > 0.0:
            direction = gradient / raw_norm
            direction_source = "normalized_analytic_gradient"
        else:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(104729 + max(0, int(measurement.sample_id)))
            signs = torch.randint(
                0, 2, x.shape, generator=generator, dtype=torch.int64
            ).mul_(2).sub_(1).to(dtype=x.dtype, device=device)
            direction = signs / torch.linalg.vector_norm(signs)
            direction_source = "sample_id_rademacher"
        analytic = float((gradient * direction).sum().detach().cpu().item())
        rows = []
        with torch.no_grad():
            for epsilon in epsilons:
                epsilon = float(epsilon)
                plus = float(_loss_for_x(
                    model, batch, x + epsilon * direction, measurement.pseudo_y
                ).detach().cpu().item())
                minus = float(_loss_for_x(
                    model, batch, x - epsilon * direction, measurement.pseudo_y
                ).detach().cpu().item())
                finite_difference = (plus - minus) / (2.0 * epsilon)
                absolute_error = abs(finite_difference - analytic)
                denominator = max(
                    abs(finite_difference), abs(analytic), float(denominator_floor)
                )
                relative_error = absolute_error / denominator
                passed = (
                    absolute_error <= absolute_tolerance
                    or relative_error <= relative_tolerance
                )
                rows.append({
                    "epsilon": epsilon,
                    "finite_difference": finite_difference,
                    "absolute_error": absolute_error,
                    "relative_error": relative_error,
                    "passed": bool(passed),
                })
    finally:
        model.train(was_training)
    if canonical_model_hash(model) != parameter_hash_before or bool(model.training) != was_training:
        raise RuntimeError("finite-difference gradient audit changed model state")
    by_epsilon = {row["epsilon"]: row for row in rows}
    return {
        "sample_id": measurement.sample_id,
        "pseudo_y": measurement.pseudo_y,
        "direction_source": direction_source,
        "analytic_directional_derivative": analytic,
        "finite_difference_eps_1e_2": (
            by_epsilon.get(1.0e-2, {}).get("finite_difference")
        ),
        "finite_difference_eps_1e_3": (
            by_epsilon.get(1.0e-3, {}).get("finite_difference")
        ),
        "absolute_error": {
            f"{epsilon:g}": row["absolute_error"]
            for epsilon, row in sorted(by_epsilon.items())
        },
        "relative_error": {
            f"{epsilon:g}": row["relative_error"]
            for epsilon, row in sorted(by_epsilon.items())
        },
        "finite_differences": rows,
        "absolute_tolerance": float(absolute_tolerance),
        "relative_tolerance": float(relative_tolerance),
        "relative_error_denominator_floor": float(denominator_floor),
        "audit_passed": any(row["passed"] for row in rows),
    }


def run_tiny_elementwise_finite_difference_audit(
    device,
    epsilon: float = 1.0e-6,
    absolute_tolerance: float = 1.0e-6,
    relative_tolerance: float = 1.0e-4,
) -> dict:
    """Verify every input element against float64 central differences."""
    from torch import nn
    from torch_geometric.data import Data

    class TinyGraphClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(2, 2, bias=True, dtype=torch.float64)
            with torch.no_grad():
                self.linear.weight.copy_(torch.tensor(
                    [[0.35, -0.20], [-0.15, 0.45]], dtype=torch.float64
                ))
                self.linear.bias.copy_(torch.tensor([0.05, -0.03], dtype=torch.float64))

        def forward(self, x, edge_index, batch):
            del edge_index
            pooled = torch.zeros(
                int(batch.max().item()) + 1, x.size(1), dtype=x.dtype, device=x.device
            )
            pooled.index_add_(0, batch, x)
            counts = torch.bincount(batch, minlength=pooled.size(0)).to(x.dtype).unsqueeze(1)
            return self.linear(pooled / counts)

    graph = Data(
        x=torch.tensor([[0.20, -0.40], [0.70, 0.10]], dtype=torch.float64),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        sample_id=0,
    )
    rng_state = capture_rng_state()
    model = TinyGraphClassifier().to(device)
    restore_rng_state(rng_state)
    measurement = measure_input_gradient(model, graph, pseudo_y=1, device=device)
    analytic = measurement.gradient.double()
    numerical = torch.empty_like(analytic)
    model.eval()
    from torch_geometric.data import Batch
    batch = Batch.from_data_list([graph.clone()]).to(device)
    base = batch.x.clone().detach()
    with torch.no_grad():
        for row in range(base.size(0)):
            for column in range(base.size(1)):
                plus = base.clone()
                minus = base.clone()
                plus[row, column] += epsilon
                minus[row, column] -= epsilon
                numerical[row, column] = float((
                    _loss_for_x(model, batch, plus, 1)
                    - _loss_for_x(model, batch, minus, 1)
                ).detach().cpu().item()) / (2.0 * epsilon)
    absolute_errors = (analytic - numerical.cpu()).abs()
    tolerance = absolute_tolerance + relative_tolerance * numerical.cpu().abs()
    return {
        "dtype": "float64",
        "epsilon": float(epsilon),
        "absolute_tolerance": float(absolute_tolerance),
        "relative_tolerance": float(relative_tolerance),
        "analytic_gradient": analytic.tolist(),
        "finite_difference_gradient": numerical.cpu().tolist(),
        "max_absolute_error": float(absolute_errors.max().item()),
        "audit_passed": bool(torch.all(absolute_errors <= tolerance).item()),
    }


def run_synthetic_gin_directional_audit(
    device,
    epsilons=(1.0e-2, 1.0e-3),
    absolute_tolerance: float = 1.0e-4,
    relative_tolerance: float = 5.0e-2,
    denominator_floor: float = 1.0e-8,
) -> dict:
    """Run the fixed float64 GIN directional finite-difference audit."""
    from torch_geometric.data import Data
    from .gin import GIN

    rng_state = capture_rng_state()
    try:
        torch.manual_seed(731)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(731)
        model = GIN(
            num_features=3,
            num_classes=2,
            hidden_units=5,
            num_layers=3,
            dropout=0.25,
            pooling="mean",
        ).double().to(device)
        graph = Data(
            x=torch.tensor(
                [[0.2, -0.1, 0.4], [0.7, 0.3, -0.2], [-0.5, 0.6, 0.1]],
                dtype=torch.float64,
            ),
            edge_index=torch.tensor(
                [[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]], dtype=torch.long
            ),
            sample_id=17,
        )
        measurement = measure_input_gradient(model, graph, pseudo_y=0, device=device)
        result = finite_difference_gradient_audit(
            model,
            graph,
            measurement,
            device,
            epsilons=epsilons,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
            denominator_floor=denominator_floor,
        )
        result["model"] = "fixed_synthetic_GIN_float64"
        return result
    finally:
        restore_rng_state(rng_state)


def select_gradient_audit_measurements(measurements: Iterable[GradientMeasurement]) -> list[GradientMeasurement]:
    ordered = sorted(
        list(measurements),
        key=lambda item: (item.normalized_gradient_norm, item.sample_id),
    )
    if not ordered:
        return []
                                                                             
                                              
    positions = [0, (len(ordered) - 1) // 2, len(ordered) - 1]
    return [ordered[position] for position in positions]


__all__ = [
    "GradientMeasurement",
    "canonical_config_hash",
    "canonical_model_hash",
    "canonical_named_tensors_hash",
    "canonical_object_hash",
    "canonical_state_table_hash",
    "capture_rng_state",
    "file_sha256",
    "finite_difference_gradient_audit",
    "measure_input_gradient",
    "run_synthetic_gin_directional_audit",
    "run_tiny_elementwise_finite_difference_audit",
    "restore_rng_state",
    "select_gradient_audit_measurements",
]
