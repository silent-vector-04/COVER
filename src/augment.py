from collections import deque
from dataclasses import dataclass

import torch
from torch_geometric.data import Data
from torch_geometric.utils import select
from torch_geometric.utils import subgraph as pyg_subgraph


@dataclass
class AugmentConfig:
    num_views: int = 8
    ratio: float = 0.10
    edge_drop: bool = True
    feature_mask: bool = True
    subgraph: bool = True
    gaussian_std: float = 0.0
    allow_composition: bool = True
    min_nodes: int = 2


def _validate_ratio(ratio: float, name: str) -> None:
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {ratio}")


def _generator_device(generator: torch.Generator) -> torch.device:
    return torch.device(getattr(generator, "device", "cpu"))


def _randperm(length: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randperm(
        length,
        generator=generator,
        device=_generator_device(generator),
    )


def _select_edge_attributes(
    data: Data,
    out: Data,
    edge_mask: torch.Tensor,
) -> None:
    for key, value in data:
        if key == "edge_index" or value is None:
            continue
        if data.is_edge_attr(key):
            out[key] = select(value, edge_mask, dim=data.__cat_dim__(key, value))


def random_edge_drop(
    data: Data,
    ratio: float,
    generator: torch.Generator,
) -> Data:
    """Drop unordered edge pairs without modifying the input graph."""
    _validate_ratio(ratio, "ratio")
    out = data.clone()
    edge_index = data.edge_index

    if ratio == 0.0 or edge_index.numel() == 0:
        return out

    num_nodes = int(data.num_nodes)
    if edge_index.min().item() < 0 or edge_index.max().item() >= num_nodes:
        raise ValueError("edge_index contains an invalid node index")

    src, dst = edge_index
    unordered_pairs = torch.stack(
        (torch.minimum(src, dst), torch.maximum(src, dst)), dim=1
    )
    _, pair_ids = torch.unique(
        unordered_pairs, dim=0, sorted=True, return_inverse=True
    )
    num_pairs = int(pair_ids.max().item()) + 1
    num_to_drop = min(int(num_pairs * ratio), num_pairs - 1)

    if num_to_drop == 0:
        return out

    pair_order = _randperm(num_pairs, generator).to(pair_ids.device)
    keep_pair = torch.ones(num_pairs, dtype=torch.bool, device=pair_ids.device)
    keep_pair[pair_order[:num_to_drop]] = False
    edge_mask = keep_pair[pair_ids]

    out.edge_index = edge_index[:, edge_mask].clone()
    _select_edge_attributes(data, out, edge_mask)
    return out


def random_feature_mask(
    data: Data,
    ratio: float,
    generator: torch.Generator,
) -> Data:
    """Mask complete node feature rows while leaving at least one row intact."""
    _validate_ratio(ratio, "ratio")
    out = data.clone()

    if data.x is None or ratio == 0.0 or data.num_nodes == 0:
        return out

    random_values = torch.rand(
        int(data.num_nodes),
        generator=generator,
        device=_generator_device(generator),
    )
    mask = (random_values < ratio).to(data.x.device)

    if bool(mask.all()):
        keep_index = _randperm(int(data.num_nodes), generator)[0].to(mask.device)
        mask[keep_index] = False

    out.x = data.x.clone()
    out.x[mask] = 0
    return out


def _random_bfs_nodes(
    edge_index: torch.Tensor,
    num_nodes: int,
    target_nodes: int,
    generator: torch.Generator,
) -> list[int]:
    adjacency = [set() for _ in range(num_nodes)]
    sources, targets = edge_index.detach().cpu().tolist()
    for source, target in zip(sources, targets):
        adjacency[source].add(target)
        adjacency[target].add(source)

    selected: list[int] = []
    visited: set[int] = set()

    while len(selected) < target_nodes:
        remaining = [node for node in range(num_nodes) if node not in visited]
        root_offset = int(_randperm(len(remaining), generator)[0].item())
        root = remaining[root_offset]
        visited.add(root)
        queue = deque([root])

        while queue and len(selected) < target_nodes:
            node = queue.popleft()
            selected.append(node)

            neighbors = sorted(
                neighbor for neighbor in adjacency[node] if neighbor not in visited
            )
            if neighbors:
                order = _randperm(len(neighbors), generator).cpu().tolist()
                for offset in order:
                    neighbor = neighbors[offset]
                    visited.add(neighbor)
                    queue.append(neighbor)

    return selected


def random_subgraph(
    data: Data,
    keep_ratio: float,
    generator: torch.Generator,
) -> Data:
    """Sample a BFS-expanded induced subgraph without modifying the input graph."""
    _validate_ratio(keep_ratio, "keep_ratio")
    num_nodes = int(data.num_nodes)

    if num_nodes == 0 or keep_ratio == 1.0:
        return data.clone()

    target_nodes = max(1, int(num_nodes * keep_ratio))
    if num_nodes >= 2:
        target_nodes = max(2, target_nodes)
    target_nodes = min(target_nodes, num_nodes)

    selected_nodes = _random_bfs_nodes(
        data.edge_index, num_nodes, target_nodes, generator
    )
    subset = torch.tensor(
        selected_nodes,
        dtype=torch.long,
        device=data.edge_index.device,
    )
    edge_index, _, edge_mask = pyg_subgraph(
        subset,
        data.edge_index,
        relabel_nodes=True,
        num_nodes=num_nodes,
        return_edge_mask=True,
    )

    out = data.clone()
    for key, value in data:
        if key == "edge_index" or value is None:
            continue
        cat_dim = data.__cat_dim__(key, value)
        if data.is_node_attr(key):
            out[key] = select(value, subset, dim=cat_dim)
        elif data.is_edge_attr(key):
            out[key] = select(value, edge_mask, dim=cat_dim)

    out.edge_index = edge_index
    out.num_nodes = target_nodes
    return out


def _validate_graph(data: Data) -> None:
    if data.num_nodes is None or int(data.num_nodes) <= 0:
        raise ValueError("augmented graph must contain at least one node")


def augment_graph(
    data: Data,
    cfg: AugmentConfig,
    generator: torch.Generator,
) -> Data:
    """Apply one or two randomly selected augmentation operators."""
    ops = []
    if cfg.edge_drop:
        ops.append(
            lambda graph: random_edge_drop(graph, cfg.ratio, generator)
        )
    if cfg.feature_mask:
        ops.append(
            lambda graph: random_feature_mask(graph, cfg.ratio, generator)
        )
    if cfg.subgraph:
        ops.append(
            lambda graph: random_subgraph(
                graph,
                keep_ratio=1.0 - cfg.ratio,
                generator=generator,
            )
        )

    out = data.clone()
    out.num_nodes = int(data.num_nodes)
    if ops:
        max_selected = min(2, len(ops)) if cfg.allow_composition else 1
        if max_selected == 1:
            num_selected = 1
        else:
            num_selected = int(
                torch.randint(
                    1,
                    max_selected + 1,
                    (1,),
                    generator=generator,
                    device=_generator_device(generator),
                ).item()
            )

        selected_indices = _randperm(len(ops), generator)[:num_selected]
        for index in selected_indices.cpu().tolist():
            out = ops[index](out)

    _validate_graph(out)
    return out


def make_views(
    data: Data,
    cfg: AugmentConfig,
    base_seed: int,
    round_id: int,
    include_clean_view: bool = False,
) -> list[Data]:
    """Create deterministic, independently seeded views of one graph."""
    if cfg.num_views < 0:
        raise ValueError(f"num_views must be non-negative, got {cfg.num_views}")
    if not hasattr(data, "sample_id"):
        raise ValueError("data.sample_id is required to generate reproducible views")

    views = []
    if include_clean_view:
        clean_view = data.clone()
        clean_view.num_nodes = int(data.num_nodes)
        views.append(clean_view)
    sample_id = int(data.sample_id)

    for view_id in range(cfg.num_views):
        view_seed = (
            base_seed
            + 100000 * round_id
            + 1000 * sample_id
            + view_id
        )
        generator = torch.Generator().manual_seed(view_seed)
        views.append(augment_graph(data, cfg, generator))

    return views


__all__ = [
    "AugmentConfig",
    "random_edge_drop",
    "random_feature_mask",
    "random_subgraph",
    "augment_graph",
    "make_views",
]
