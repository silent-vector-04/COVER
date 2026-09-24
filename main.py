import argparse
import math

import torch
from torch_geometric.loader import DataLoader

from src import GIN, WeightedLoss, load_data, load_data_fold, str2bool, train_iterations
from src.reproducibility import set_seed


PRIORS = {
    'MUTAG': 0.6648936170212766,
    'NCI1': 0.5004866180048662,
    'NCI109': 0.5037557547855586,
    'PROTEINS': 0.4043126684636119,
    'BAMultiShapes': 0.5,
}


def parse_args():
    p = argparse.ArgumentParser(description='Train DUNE.')
    p.add_argument('--data', default='MUTAG')
    p.add_argument('--observed-label-ratio', type=float, default=0.1)
    p.add_argument('--class-prior', type=float, default=None)
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--degree-x', type=str2bool, default=True)
    p.add_argument('--random-drop', type=float, default=0.0)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--meta-lr', type=float, default=0.01)
    p.add_argument('--decay', type=float, default=0.0)
    p.add_argument('--schedule', type=str2bool, default=True)
    p.add_argument('--units', type=int, default=64)
    p.add_argument('--layers', type=int, default=5)
    p.add_argument('--dropout', type=float, default=0.5)
    p.add_argument('--pooling', default='mean')
    p.add_argument('--loss', default='dump')
    p.add_argument('--verbose', type=int, default=10)
    return p.parse_args()


def configure(args):
    args.class_prior = PRIORS.get(args.data) if args.class_prior is None else args.class_prior
    if args.class_prior is None or not math.isfinite(args.class_prior) or not 0 < args.class_prior < 1:
        raise ValueError('class prior must be supplied or defined for the dataset')
    args.class_prior_source = 'embedded_prior_known'
    args.enable_m1 = args.enable_m2 = args.enable_m3 = args.enable_m4 = args.enable_m5 = True
    args.m1_diagnostic_only = args.m2_diagnostic_only = False
    args.m3_diagnostic_only = args.m4_diagnostic_only = False
    args.aug_views, args.aug_ratio = 8, 0.10
    args.subgroup_sizes, args.subgroup_bootstrap = [1, 2, 4, 8], 8
    args.scope_lambda, args.subgroup_grouping_mode = 0.70, 'random'
    args.subgroup_aggregation = 'mean'
    args.gog_k, args.gog_chunk_size = 3, 2048
    args.ppr_teleport, args.ppr_steps, args.ppr_max_steps, args.ppr_tol = 0.1, 20, 200, 1e-6
    args.anchor_evidence, args.m3_weak_evidence, args.weak_evidence_scale = 10.0, False, 1.0
    args.joint_threshold, args.margin_min = 0.70, 0.20
    args.prototype_topk, args.round_fraction = 12, 0.25
    args.mee_rule, args.m5_prototype_filter, args.m5_distance_quantile = 'prototype', 'late_distance', 0.90
    args.m5_inner_validation, args.max_outer_rounds = False, 3
    args.patience_rounds, args.min_new_pseudo = 2, 1
    args.min_val_improvement, args.outer_val_fraction = 0.001, 0.10
    args.print_all, args.run_root = False, None
    return args


def main():
    args = configure(parse_args())
    args.seed += args.fold
    set_seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    data = load_data(args.data, args.degree_x)
    train_graphs, test_graphs = load_data_fold(
        args.data, args.fold, args.degree_x, args.observed_label_ratio,
        random_drop=args.random_drop,
    )
    model = GIN(data.num_features, data.num_classes, args.units, args.layers, args.dropout, pooling=args.pooling).to(device)
    loss = WeightedLoss(class_prior=args.class_prior)
    train_iterations(
        args, model, loss, DataLoader(test_graphs, batch_size=args.batch_size),
        train_graphs, args.class_prior, device, num_iterations=3,
    )


if __name__ == '__main__':
    main()
