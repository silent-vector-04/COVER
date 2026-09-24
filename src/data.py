import json
import os
import random
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn.functional as F
from torch_geometric.datasets import (
    TUDataset, UPFD, BA2MotifDataset, BAMultiShapesDataset,
)
from torch_geometric.data import InMemoryDataset, Data
from torch_geometric.utils import contains_self_loops, contains_isolated_nodes, \
    is_undirected, to_networkx, degree
from collections import Counter

ROOT = '../data'
DATASETS = ['DD', 'MUTAG', 'NCI1', 'NCI109', 'PROTEINS', 'PTC_MR', 'COLLAB', 'Twitter', 'ENZYMES', 'BA2Motif', 'BAMultiShapes',]

def drop_edges(graph, drop_rate, seed=0):
    edge_index = graph.edge_index
    num_edges = edge_index.size(1)
    if drop_rate <= 0.0 or num_edges == 0:
        return graph
    num_to_drop = int(num_edges * drop_rate)
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(num_edges, generator=generator)
    keep_indices = perm[num_to_drop:]
    new_edge_index = edge_index[:, keep_indices]
    new_graph = graph.clone()
    new_graph.edge_index = new_edge_index
    return new_graph

def drop_graphs(graphs, drop_rate, seed=0):
    if drop_rate <= 0.0 or len(graphs) == 0:
        return graphs
    num_graphs = len(graphs)
    num_to_keep = int(num_graphs * (1.0 - drop_rate))
    rng = random.Random(seed)
    indices = list(range(num_graphs))
    rng.shuffle(indices)
    selected_indices = indices[:num_to_keep]
    return [graphs[i] for i in selected_indices]

def to_degree_features(data, cap=64):
    xs = []
    for g in data:
        d = degree(g.edge_index[0], num_nodes=g.num_nodes).long()
        d = torch.clamp(d, max=cap)
        x = F.one_hot(d, num_classes=cap+1).float()
        xs.append(x)
    X = torch.cat(xs, dim=0).contiguous()
    return X

def _parse_dataset_spec(spec: str):
    low = spec.lower()
    if low in ('ba2motif', 'ba-2motif', 'ba2'):
        return ('BA2Motif', {})
    if low in ('bamultishapes', 'ba-multishapes', 'bamulti'):
        return ('BAMultiShapes', {})
    return ('TU', {'name': spec})

class _ListInMemoryDataset(InMemoryDataset):
    def __init__(self, data_list):
        super().__init__(root='')
        self.data, self.slices = self.collate(data_list)

def load_data(dataset, degree_x=True):
    family, args = _parse_dataset_spec(dataset)
    if family == 'TU':
        name = args['name']
        if name == 'Twitter':
            name = 'TWITTER-Real-Graph-Partial'
            
                                                   
        data = TUDataset(root=os.path.join(ROOT, 'graphs'), name=name, use_node_attr=False)
        data.data.edge_attr = None
        if data.num_node_features == 0:
            node_counts = [g.num_nodes for g in data]
            data.slices['x'] = torch.tensor([0] + node_counts).cumsum(0)
            if degree_x:
                data.data.x = to_degree_features(data)
            else:
                num_all_nodes = sum(node_counts)
                data.data.x = torch.ones((num_all_nodes, 1), dtype=torch.float32)
        if name == 'ENZYMES':
            labels = data.data.y.tolist()
            counter = Counter(labels)
            most_common_class, _ = counter.most_common(1)[0]
            binary_labels = [1 if y == most_common_class else 0 for y in labels]
            data.data.y = torch.tensor(binary_labels, dtype=torch.long)
        return data

    elif family == 'UPFD':
        upfd_root = os.path.join(ROOT, 'UPFD')
        all_list = []
        for split in ('train', 'val', 'test'):
            ds = UPFD(root=upfd_root, name=args['name'], feature=args['feature'], split=split)
            all_list.extend([ds[i] for i in range(len(ds))])
        data = _ListInMemoryDataset(all_list)
        data.data.edge_attr = None
        return data
    elif family == 'BA2Motif':
        return BA2MotifDataset(root=os.path.join(ROOT, 'BA2Motif'))
    elif family == 'BAMultiShapes':
        return BAMultiShapesDataset(root=os.path.join(ROOT, 'BAMultiShapes'))
    else:
        raise ValueError(f"Unknown dataset spec: {dataset}")

def load_data_fold(dataset, fold, degree_x=True, observed_labeled_ratio=0.5, num_folds=10, seed=0, random_drop=0.0):
    assert 0 <= fold < 10
    data = load_data(dataset, degree_x)
    path = os.path.join(ROOT, 'splits', dataset, f'{fold}.json')
    if not os.path.exists(path):
        skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
        trn_idx, test_idx = list(skf.split(np.zeros(data.len()), data.data.y))[fold]
        trn_idx = [int(e) for e in trn_idx]
        test_idx = [int(e) for e in test_idx]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(dict(training=trn_idx, test=test_idx), f, indent=4)
    with open(path) as f:
        indices = json.load(f)
    trn_graphs = [data[i] for i in indices['training']]
    test_graphs = [data[i] for i in indices['test']]
    print(f"# pos in original train: {sum(g.y.item() == 1 for g in trn_graphs)} / {len(trn_graphs)}")
    pu_trn_graphs = convert_to_pu_setting(trn_graphs, observed_labeled_ratio)
    if random_drop > 0.0:
        pu_trn_graphs = [drop_edges(g, random_drop, seed=seed + i) for i, g in enumerate(pu_trn_graphs)]
        test_graphs = [drop_edges(g, random_drop, seed=seed + 1000 + i) for i, g in enumerate(test_graphs)]
    for sample_id, graph in enumerate(pu_trn_graphs):
        graph.sample_id = torch.tensor(sample_id, dtype=torch.long)
        graph.idx = torch.tensor(sample_id, dtype=torch.long)
    print(f"# pos in modified train: {sum(g.y.item() == 1 for g in pu_trn_graphs)} / {len(pu_trn_graphs)}")
    print(f"# pos in test: {sum(g.y.item() == 1 for g in test_graphs)} / {len(test_graphs)}")
    return pu_trn_graphs, test_graphs

def convert_to_pu_setting(graphs, observed_label_ratio=0.5, seed=0):
                   
    for graph in graphs:
        graph.oracle_y = graph.y.clone()

                             
    rng = random.Random(seed)
    pos_indices = [i for i, g in enumerate(graphs) if g.y.item() == 1]
    rng.shuffle(pos_indices)
    num_observed = int(len(pos_indices) * observed_label_ratio)
    observed_pos_indices = set(pos_indices[:num_observed])

             
    for i, g in enumerate(graphs):
                                                     
        if g.y.item() == 1 and i not in observed_pos_indices:
            g.y = torch.tensor([0])
                          
                         
                              

                           
    for g in graphs:
        g.pu_y = g.y.clone()
        g.is_observed_pos = bool(g.y.item() == 1)
        g.pseudo_y = torch.tensor(-1, dtype=torch.long)
        g.pseudo_conf = torch.tensor(0.0)
        g.pool_state = torch.tensor(0, dtype=torch.long)
        g.pseudo_round = torch.tensor(-1, dtype=torch.long)

    return graphs


def materialize_training_graphs(original_graphs, state_table):
    from .state import ACCEPTED, SampleState

    if isinstance(state_table, dict):
        states = state_table
    else:
        states = {state.sample_id: state for state in state_table}
    materialized = []
    seen_ids = set()
    for graph in original_graphs:
        if not hasattr(graph, 'sample_id') or not hasattr(graph, 'pu_y'):
            raise ValueError('graphs must contain sample_id and pu_y')
        sample_id = int(graph.sample_id)
        if sample_id in seen_ids or sample_id not in states:
            raise ValueError('state_table must uniquely cover every graph')
        seen_ids.add(sample_id)
        state = states[sample_id]
        if not isinstance(state, SampleState) or state.sample_id != sample_id:
            raise ValueError('state_table entries must match graph sample_id')
        if int(graph.pu_y.item()) != int(state.pu_y):
            raise ValueError('SampleState.pu_y must match the immutable graph pu_y')

        out = graph.clone()
        is_observed = bool(getattr(graph, 'is_observed_pos', state.pu_y == 1))
        if is_observed:
            train_y = 1
            pseudo_weight = 1.0
            is_pseudo = False
        elif state.pool_state == ACCEPTED:
            if state.pseudo_y not in (0, 1):
                raise ValueError('accepted state must have a binary pseudo_y')
            train_y = int(state.pseudo_y)
            pseudo_weight = float(state.pseudo_conf)
            if not 0.0 <= pseudo_weight <= 1.0:
                raise ValueError('accepted pseudo_conf must be in [0, 1]')
            is_pseudo = True
        else:
            train_y = int(state.pu_y)
            pseudo_weight = 1.0
            is_pseudo = False

        out.train_y = torch.tensor(train_y, dtype=torch.long)
        out.pseudo_weight = torch.tensor(pseudo_weight, dtype=torch.float32)
        out.is_pseudo = torch.tensor(is_pseudo, dtype=torch.bool)
        out.is_observed_pos = torch.tensor(is_observed, dtype=torch.bool)
        out.pool_state = torch.tensor(state.pool_state, dtype=torch.long)
        out.pseudo_y = torch.tensor(state.pseudo_y, dtype=torch.long)
        out.pseudo_conf = torch.tensor(state.pseudo_conf, dtype=torch.float32)
        out.pseudo_round = torch.tensor(state.pseudo_round, dtype=torch.long)
        out.cooldown_until = torch.tensor(state.cooldown_until, dtype=torch.long)
        out.accepted_episode = torch.tensor(
            state.accepted_episode, dtype=torch.long
        )
        out.idx = out.sample_id.clone()
        materialized.append(out)

    if seen_ids != set(states):
        raise ValueError('state_table contains samples absent from original_graphs')
    return materialized

def is_connected(graph):
    return nx.is_connected(to_networkx(graph, to_undirected=True))

def print_stats():
    for data in DATASETS:
        out = load_data(data)
        num_graphs = len(out)
        num_nodes = out.data.x.size(0)
        num_edges = out.data.edge_index.size(1) // 2
        num_features = out.num_features
        num_classes = out.num_classes
        print(f'{data}\t{num_graphs}\t{num_nodes}\t{num_edges}\t{num_features}\t' f'{num_classes}', end='\t')
        undirected, self_loops, onehot, connected, isolated_nodes = \
            True, False, True, True, False
        for graph in out:
            if not is_undirected(graph.edge_index, num_nodes=graph.num_nodes):
                undirected = False
            if contains_self_loops(graph.edge_index):
                self_loops = True
            if ((graph.x > 0).sum(dim=1) != 1).sum() > 0:
                onehot = False
            if not is_connected(graph):
                connected = False
            if contains_isolated_nodes(graph.edge_index, num_nodes=graph.num_nodes):
                isolated_nodes = True
        print(f'{undirected}\t{self_loops}\t{onehot}\t{connected}\t{isolated_nodes}')

def download():
    for data in DATASETS:
        load_data(data)
    for fold in range(10):
        load_data_fold(data, fold)

if __name__ == '__main__':
    download()
    print_stats()
