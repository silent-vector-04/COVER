from sklearn.metrics import f1_score, accuracy_score
from copy import deepcopy
import csv
import json
from pathlib import Path
import random
import time
import numpy as np

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from .loss import *
from .utils import *
from .augment import AugmentConfig
from .intra_consensus import build_intra_cache
from .subgroup import (
    SubgroupConfig,
    precompute_subgroup_candidates,
    select_precomputed_subgroup_consensus,
    update_intra_cache_with_subgroups,
    validate_precomputed_subgroup_candidates,
)
from .gog import (
    GoGConfig,
    build_m3_cache,
    build_row_normalized_adjacency,
    cosine_knn,
    extract_embeddings,
    extract_m3_inputs,
)
from .data import materialize_training_graphs
from .fusion import (
    first_stage_admission,
    fuse_uncertainties_and_distributions,
)
from .prototype import build_class_prototypes, verify_prototype_agreement
from .state import ACCEPTED, COOLDOWN, UNLABELED, SampleState
from .records import SampleDynamics, make_epoch_schedule
from .mee import (
    build_three_stage_removal_sets,
    combine_mee_flags,
    move_to_cooldown,
    paper_mee,
    prototype_drift_mee,
    release_expired_cooldowns,
)
from .m5_audit import (
    canonical_config_hash,
    canonical_model_hash,
    canonical_named_tensors_hash,
    canonical_object_hash,
    canonical_state_table_hash,
    capture_rng_state,
    file_sha256,
    restore_rng_state,
    run_synthetic_gin_directional_audit,
    run_tiny_elementwise_finite_difference_audit,
)


def _data_target(data):
    return data.train_y if hasattr(data, 'train_y') else data.y


def _run_root(args):
    value = getattr(args, 'run_root', None)
    return None if value in (None, '') else Path(value)




def _initial_state_table(graphs):
    state_table = {}
    for graph in graphs:
        sample_id = int(graph.sample_id)
        if sample_id in state_table:
            raise ValueError(f'duplicate sample_id: {sample_id}')
        state_table[sample_id] = SampleState(
            sample_id=sample_id,
            pu_y=int(graph.pu_y.item()),
        )
    if sorted(state_table) != list(range(len(graphs))):
        raise ValueError('M4 requires contiguous sample_id values from zero')
    return state_table


def _run_m4_admission(
    args,
    model,
    graphs,
    state_table,
    intra_cache,
    m3_cache,
    prior,
    device,
):
    started_at = time.perf_counter()
    sample_ids = list(range(len(graphs)))
    p_subgroup = torch.stack([
        torch.as_tensor(intra_cache[sample_id]['p_subgroup']).float()
        for sample_id in sample_ids
    ])
    u_intra = torch.tensor([
        float(intra_cache[sample_id]['u_aug'])
        for sample_id in sample_ids
    ])
    p_gog = torch.stack([
        torch.as_tensor(m3_cache[sample_id]['p_gog']).float()
        for sample_id in sample_ids
    ])
    u_gog = torch.tensor([
        float(m3_cache[sample_id]['u_epi_gog'])
        for sample_id in sample_ids
    ])
    y_subgroup = p_subgroup.argmax(dim=1)
    y_gog = p_gog.argmax(dim=1)
    fusion = fuse_uncertainties_and_distributions(
        u_intra=u_intra,
        p_subgroup=p_subgroup,
        u_gog=u_gog,
        p_gog=p_gog,
    )

    pool_state = torch.tensor([
        state_table[sample_id].pool_state for sample_id in sample_ids
    ])
    pu_y = torch.tensor([
        state_table[sample_id].pu_y for sample_id in sample_ids
    ])
    first_stage = first_stage_admission(
        y_subgroup=y_subgroup,
        y_gog=y_gog,
        c_joint=fusion['c_joint'],
        margin=fusion['margin'],
        pool_state=pool_state,
        prior=prior,
        joint_threshold=getattr(args, 'joint_threshold', 0.80),
        margin_min=getattr(args, 'margin_min', 0.20),
        round_fraction=getattr(args, 'round_fraction', 0.25),
        pu_y=pu_y,
    )

    embeddings = extract_embeddings(
        model,
        graphs,
        batch_size=args.batch_size,
        device=device,
    )
    is_observed_pos = torch.tensor([
        bool(graph.is_observed_pos)
        for graph in sorted(graphs, key=lambda item: int(item.sample_id))
    ])
    bottom_neg_ids = torch.tensor([
        sample_id
        for sample_id in sample_ids
        if bool(m3_cache[sample_id]['is_neg_anchor'])
    ], dtype=torch.long)
    u_joint = 1.0 - fusion['c_joint']
    prototypes = build_class_prototypes(
        embeddings=embeddings,
        sample_states=state_table,
        u_joint=u_joint,
        is_observed_pos=is_observed_pos,
        bottom_neg_ids=bottom_neg_ids,
        prototype_topk=getattr(args, 'prototype_topk', 12),
        train_mask=torch.ones(len(graphs), dtype=torch.bool),
    )
    prototype_pass = verify_prototype_agreement(
        embeddings=embeddings,
        candidate_samples=first_stage['accept_mask'],
        y_joint=fusion['y_joint'],
        prototype_data=prototypes,
        distance_quantile=getattr(
            args, 'prototype_distance_quantile', 0.90
        ),
        train_mask=torch.ones(len(graphs), dtype=torch.bool),
    )
    final_accept = first_stage['accept_mask'] & prototype_pass
    accepted_ids = torch.nonzero(final_accept, as_tuple=False).flatten()
    accepted_labels = fusion['y_joint'][final_accept]
    accepted_pos = int((accepted_labels == 1).sum().item())
    accepted_neg = int((accepted_labels == 0).sum().item())
    accepted_total = int(final_accept.sum().item())
    accepted_positive_fraction = (
        float(accepted_pos / accepted_total) if accepted_total else 0.0
    )
    unlabeled_count = first_stage['unlabeled_count']

    oracle = torch.tensor([
        int(graph.oracle_y.item())
        for graph in sorted(graphs, key=lambda item: int(item.sample_id))
    ])
    accepted_precision = None
    if accepted_ids.numel() > 0:
        accepted_precision = float(
            (fusion['y_joint'][accepted_ids] == oracle[accepted_ids])
            .float().mean().item()
        )
    rejected_mask = first_stage['candidate_mask'] & ~final_accept
    rejected_ids = torch.nonzero(rejected_mask, as_tuple=False).flatten()
    rejected_precision = None
    if rejected_ids.numel() > 0:
        rejected_precision = float(
            (fusion['y_joint'][rejected_ids] == oracle[rejected_ids])
            .float().mean().item()
        )
    first_stage_count = int(first_stage['accept_mask'].sum().item())
    summary = {
        'num_samples': len(graphs),
        'unlabeled_count': unlabeled_count,
        'num_candidates_before_quota': int(
            first_stage['candidate_mask'].sum().item()
        ),
        'num_quota_truncated': int(
            first_stage['quota_truncated_mask'].sum().item()
        ),
        'num_after_quota': first_stage_count,
        'num_prototype_passed': accepted_total,
        'prototype_pass_rate': (
            float(accepted_total / first_stage_count)
            if first_stage_count else 0.0
        ),
        'accepted_positive': accepted_pos,
        'accepted_negative': accepted_neg,
        'coverage': (
            float(accepted_total / unlabeled_count)
            if unlabeled_count else 0.0
        ),
        'accepted_oracle_precision': accepted_precision,
        'rejected_oracle_precision': rejected_precision,
        'accepted_positive_fraction': accepted_positive_fraction,
        'class_ratio_deviation': float(
            accepted_positive_fraction - float(prior)
        ),
        'prior': float(prior),
        'joint_threshold': float(getattr(args, 'joint_threshold', 0.80)),
        'margin_min': float(getattr(args, 'margin_min', 0.20)),
        'max_pos_accept': first_stage['max_pos_accept'],
        'max_neg_accept': first_stage['max_neg_accept'],
        'extra_runtime_seconds': float(time.perf_counter() - started_at),
    }
    cache = {}
    for sample_id in sample_ids:
        cache[sample_id] = {
            'sample_id': sample_id,
            'p_joint': fusion['p_joint'][sample_id].detach().cpu(),
            'y_joint': int(fusion['y_joint'][sample_id].item()),
            'c_joint': float(fusion['c_joint'][sample_id].item()),
            'margin': float(fusion['margin'][sample_id].item()),
            'candidate': bool(first_stage['candidate_mask'][sample_id].item()),
            'after_quota': bool(first_stage['accept_mask'][sample_id].item()),
            'prototype_pass': bool(prototype_pass[sample_id].item()),
            'proposed_accept': bool(final_accept[sample_id].item()),
        }
    return final_accept, fusion, cache, summary


def train_model(
    args,
    model,
    loss_func,
    optimizer,
    scheduler,
    trn_loader,
    test_loader,
    trn_graphs,
    prior,
    device,
    dynamics=None,
    state_table=None,
    trajectory_audit=None,
    mirror_legacy_loader_rng=False,
    validation_callback=None,
):

    if args.verbose > 0:
        print(' epochs\t   loss trn_acc test_acc trn_f1 test_f1')

    out_list = dict(trn_loss=[], trn_acc=[], test_loss=[], test_acc=[], trn_f1=[], test_f1=[])

    if args.loss == 'dump':
        hop_weights = torch.ones(
            (len(trn_graphs), model.num_layers),
            device=device,
        ) / model.num_layers

    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0

        if args.loss == 'dump':
            instance_weights, val_mask = compute_instance_weights(model, loss_func, trn_graphs, device, prior, lr=args.meta_lr,
                                                        hop_weights=hop_weights)
            hop_weights = compute_hop_weights(model, loss_func, trn_graphs, device, val_mask, lr=args.meta_lr,
                                              instance_weights=instance_weights)
            model.inst_w = instance_weights
        else:
            instance_weights = None
            hop_weights = None

        if mirror_legacy_loader_rng:
                                                                         
                                                                             
                                                                             
                                                                             
            torch.empty((), dtype=torch.int64).random_()

        for data in trn_loader:
            data = data.to(device)

            if args.loss == 'dump':
                inst_w = instance_weights[data.idx].to(device) if hasattr(data, 'idx') else None
                hop_w = hop_weights[data.idx].to(device) if hasattr(data, 'idx') else None
                target = _data_target(data)
                pseudo_weight = (
                    data.pseudo_weight
                    if hasattr(data, 'train_y')
                    and hasattr(data, 'pseudo_weight')
                    else None
                )
                is_observed_pos = (
                    data.is_observed_pos
                    if hasattr(data, 'train_y')
                    and hasattr(data, 'is_observed_pos')
                    else None
                )

                output = model(data.x, data.edge_index, data.batch, hop_weights=hop_w)
                loss = loss_func(
                    output,
                    target,
                    instance_weight=inst_w,
                    pseudo_weight=pseudo_weight,
                    is_observed_pos=is_observed_pos,
                )
            else:
                output = model(data.x, data.edge_index, data.batch)
                loss = loss_func(output, _data_target(data))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()

        if args.schedule:
            scheduler.step()

        trn_loss = loss_sum / len(trn_loader)
        trn_acc, trn_f1 = eval_model(model, trn_loader, device)
        test_loss = eval_loss(model, loss_func, test_loader, device)
        test_acc, test_f1 = eval_model(model, test_loader, device)

                                                                              
                                                                              
        if dynamics is not None:
            if state_table is None:
                raise ValueError('M5 dynamics requires state_table')
            dynamics.record_epoch(
                model=model,
                graphs=trn_graphs,
                state_table=state_table,
                device=device,
                epoch=epoch + 1,
            )

        out_list['trn_loss'].append(trn_loss)
        out_list['trn_acc'].append(trn_acc)
        out_list['trn_f1'].append(trn_f1)
        out_list['test_loss'].append(test_loss)
        out_list['test_acc'].append(test_acc)
        out_list['test_f1'].append(test_f1)

        if trajectory_audit is not None:
            trajectory_audit.append(
                _capture_prediction_trajectory(model, test_loader, device, epoch + 1)
            )

        if validation_callback is not None:
                                                                             
                                                                             
                                                                  
            validation_callback(epoch + 1, model)

        if args.verbose > 0 and (epoch + 1) % args.verbose == 0:
            print(f'{epoch + 1:7d}\t{trn_loss:7.4f}\t{trn_acc:7.4f}\t{test_acc:7.4f}\t{trn_f1:7.4f}\t{test_f1:7.4f}')

    return out_list


@torch.no_grad()
def _capture_prediction_trajectory(model, loader, device, epoch):
    was_training = bool(model.training)
    rng_state = capture_rng_state()
    try:
        model.eval()
        logits = []
        predictions = []
        for batch in loader:
            batch = batch.to(device)
            output = model(batch.x, batch.edge_index, batch.batch)
            if not torch.isfinite(output).all():
                raise RuntimeError('Stage-3 trajectory contains NaN or Inf logits')
            output_cpu = output.detach().cpu()
            logits.append(output_cpu)
            predictions.append(output_cpu.argmax(dim=-1))
    finally:
        model.train(was_training)
        restore_rng_state(rng_state)
    all_logits = torch.cat(logits, dim=0)
    all_predictions = torch.cat(predictions, dim=0)
    return {
        'epoch': int(epoch),
        'logits': all_logits,
        'predictions': all_predictions,
        'logits_sha256': canonical_named_tensors_hash([('logits', all_logits)]),
        'predictions_sha256': canonical_named_tensors_hash(
            [('predictions', all_predictions)]
        ),
    }


def _build_m4_evidence(args, model, graphs, device, round_id, artifact_root=None):
    m1_cfg = AugmentConfig(
        num_views=getattr(args, 'aug_views', 8),
        ratio=getattr(args, 'aug_ratio', 0.10),
    )
    if artifact_root is None and _run_root(args) is not None:
        root = _run_root(args)
        m1_dir = root / 'm1'
        m2_dir = root / 'm2'
        m3_dir = root / 'm3'
    elif artifact_root is None:
        m1_dir = Path('runs') / 'm1' / str(args.data) / str(args.fold)
        m2_dir = Path('runs') / 'm2' / str(args.data) / str(args.fold)
        m3_dir = Path('runs') / 'm3' / str(args.data) / str(args.fold)
    else:
        artifact_root = Path(artifact_root)
        m1_dir = artifact_root / 'm1'
        m2_dir = artifact_root / 'm2'
        m3_dir = artifact_root / 'm3'
    m1_dir.mkdir(parents=True, exist_ok=True)
    cache_path = m1_dir / f'round_{round_id}_intra.pt'
    intra_cache = build_intra_cache(
        model=model,
        graphs=graphs,
        cfg=m1_cfg,
        device=device,
        seed=args.seed,
        round_id=round_id,
        output_path=cache_path,
    )
    m2_cfg = SubgroupConfig(
        candidate_sizes=tuple(getattr(args, 'subgroup_sizes', (1, 2, 4, 8))),
        tradeoff_lambda=getattr(args, 'scope_lambda', 0.7),
        bootstrap_repeats=getattr(args, 'subgroup_bootstrap', 8),
        grouping_mode=getattr(args, 'subgroup_grouping_mode', 'random'),
        aggregation_mode=getattr(args, 'subgroup_aggregation', 'mean'),
    )
                                                                          
                                       
    m2_summary = update_intra_cache_with_subgroups(
        intra_cache=intra_cache,
        cfg=m2_cfg,
        seed=args.seed,
        oracle_labels=None,
    )
    m2_dir.mkdir(parents=True, exist_ok=True)
    torch.save(intra_cache, m2_dir / f'round_{round_id}_subgroup.pt')
    (m2_dir / f'round_{round_id}_subgroup_summary.json').write_text(
        json.dumps(m2_summary, indent=2, sort_keys=True), encoding='utf-8'
    )

    m3_cfg = GoGConfig(k=getattr(args, 'gog_k', 3))
    m3_dir.mkdir(parents=True, exist_ok=True)
    m3_cache, m3_summary = build_m3_cache(
        model=model,
        graphs=graphs,
        device=device,
        batch_size=args.batch_size,
        cfg=m3_cfg,
        num_classes=2,
        chunk_size=getattr(args, 'gog_chunk_size', 2048),
        teleport=getattr(args, 'ppr_teleport', 0.1),
        steps=(
            getattr(args, 'ppr_max_steps')
            if getattr(args, 'ppr_max_steps', None) is not None
            else getattr(args, 'ppr_steps', 20)
        ),
        tol=getattr(args, 'ppr_tol', 1e-6),
        anchor_evidence=getattr(args, 'anchor_evidence', 10.0),
        weak_evidence=getattr(args, 'm3_weak_evidence', False),
        weak_evidence_scale=getattr(args, 'weak_evidence_scale', 1.0),
        intra_cache=intra_cache,
        oracle_labels=None,
        output_path=m3_dir / f'round_{round_id}_gog.pt',
    )
    (m3_dir / f'round_{round_id}_gog_summary.json').write_text(
        json.dumps(m3_summary, indent=2, sort_keys=True), encoding='utf-8'
    )
    return intra_cache, m3_cache, {'m2': m2_summary, 'm3': m3_summary}


def _apply_m4_acceptance(state_table, final_accept, fusion, round_id, dynamics):
    accepted_ids = torch.nonzero(final_accept, as_tuple=False).flatten().tolist()
    planned = []
    for sample_id in accepted_ids:
        state = state_table[sample_id]
        if state.pu_y == 1:
            raise RuntimeError('observed positive cannot be pseudo-labeled')
        if state.pool_state != 0:
            raise RuntimeError('M4 may only transition UNLABELED -> ACCEPTED')
        planned.append((
            sample_id,
            int(fusion['y_joint'][sample_id].item()),
            float(fusion['c_joint'][sample_id].item()),
        ))
    for sample_id, pseudo_y, pseudo_conf in planned:
        state = state_table[sample_id]
        state.pseudo_y = pseudo_y
        state.pseudo_conf = pseudo_conf
        state.pool_state = ACCEPTED
        state.pseudo_round = round_id
        episode = dynamics.start_episode(
            sample_id=sample_id,
            accepted_round=round_id,
            pseudo_y=pseudo_y,
            pseudo_conf=pseudo_conf,
        )
        state.accepted_episode = episode.episode_id
    return [sample_id for sample_id, _, _ in planned]






def _stage_artifact(result, runtime_seconds, optimizer_epochs):
    """Experiment-only metrics; never used to choose a training action."""
    return {
        'final_macro_f1': float(result['test_f1'][-1]),
        'final_accuracy': float(result['test_acc'][-1]),
        'runtime_seconds': float(runtime_seconds),
        'optimizer_epochs': int(optimizer_epochs),
    }

def _require_m5_prerequisites(args):
    """Validate the shared M5 preconditions before either execution mode."""
    if not getattr(args, 'enable_m4', False):
        raise ValueError('M5 requires M4 admission; set --enable-m4 true')
    if getattr(args, 'm4_diagnostic_only', True):
        raise ValueError('M5 requires --m4-diagnostic-only false')
    if not (
        getattr(args, 'enable_m1', False)
        and getattr(args, 'enable_m2', False)
        and getattr(args, 'enable_m3', False)
    ):
        raise ValueError('M5 requires M1, M2, and M3 evidence')
    schedule = make_epoch_schedule(args.epochs)
    if schedule.late_epoch > args.epochs:
        raise ValueError('M5 requires --epochs >= 4 so all 1-based checkpoints exist')
    return schedule


def _m5_artifact_dir(args, protocol):
    root = _run_root(args)
    directory = (
        root / 'm5'
        if root is not None
        else Path('runs') / 'm5' / str(args.data) / str(args.fold)
    )
    run_name = getattr(args, 'm5_run_name', None)
    if run_name:
        if Path(run_name).name != run_name or run_name in ('.', '..'):
            raise ValueError('--m5-run-name must be a single directory name')
        directory = directory / run_name
    if protocol:
        directory = directory / protocol
    directory.mkdir(parents=True, exist_ok=True)
    return directory


M4_JOINT_THRESHOLD_VALUES = (0.80, 0.75, 0.70)
M4_JOINT_THRESHOLD_CONFIRMATION_VALUES = (0.80, 0.70)
M3_GOG_K_DIAGNOSTIC_VALUES = (2, 3, 4)
M2_LAMBDA_DIAGNOSTIC_VALUES = (0.5, 0.7, 0.9)
M1_AUG_RATIO_DIAGNOSTIC_VALUES = (0.05, 0.10, 0.15, 0.20)
M1_AUG_RATIO_VALIDATION_VALUES = M1_AUG_RATIO_DIAGNOSTIC_VALUES

def _train_m5_three_stage(
    args, model, loss_func, test_loader, trn_graphs, prior, device
):
    schedule = _require_m5_prerequisites(args)
    started_at = time.perf_counter()
    state_table = _initial_state_table(trn_graphs)
    m5_dir = _m5_artifact_dir(args, protocol=None)

    warm_graphs = deepcopy(trn_graphs)
    warm_loader = DataLoader(warm_graphs, batch_size=args.batch_size)
    warm_optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.decay)
    warm_scheduler = torch.optim.lr_scheduler.StepLR(warm_optimizer, step_size=50, gamma=0.5)
    args.loss = 'ce'
    warm_started = time.perf_counter()
    warm_result = train_model(
        args, model, balancedCELoss(), warm_optimizer, warm_scheduler,
        warm_loader, test_loader, warm_graphs, prior, device,
    )
    warm_runtime = time.perf_counter() - warm_started

    intra_cache, m3_cache, evidence_summary = _build_m4_evidence(
        args, model, trn_graphs, device, round_id=0
    )
    final_accept, fusion, m4_cache, m4_summary = _run_m4_admission(
        args, model, trn_graphs, state_table, intra_cache, m3_cache, prior, device
    )
    dynamics = SampleDynamics(schedule)
    admitted_ids = _apply_m4_acceptance(
        state_table, final_accept, fusion, round_id=0, dynamics=dynamics
    )

    stage2_graphs = materialize_training_graphs(trn_graphs, state_table)
    stage2_loader = DataLoader(stage2_graphs, batch_size=args.batch_size)
    stage2_optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.decay)
    stage2_scheduler = torch.optim.lr_scheduler.StepLR(stage2_optimizer, step_size=50, gamma=0.5)
    args.loss = 'dump'
    stage2_started = time.perf_counter()
    stage2_result = train_model(
        args, model, WeightedLoss(class_prior=prior), stage2_optimizer,
        stage2_scheduler, stage2_loader, test_loader, stage2_graphs, prior,
        device, dynamics=dynamics, state_table=state_table,
    )
    stage2_runtime = time.perf_counter() - stage2_started

    graphs_by_id = {int(graph.sample_id): graph for graph in trn_graphs}
    prototype_flags, prototype_summary = prototype_drift_mee(
        dynamics.active_episodes(), state_table, trn_graphs,
        prototype_topk=getattr(args, 'prototype_topk', 12),
        mid_snapshot=dynamics.prototype_embeddings.get(schedule.mid_epoch),
        late_snapshot=dynamics.prototype_embeddings.get(schedule.late_epoch),
        bottom_neg_ids=[
            sample_id for sample_id, cache in m3_cache.items()
            if bool(cache['is_neg_anchor'])
        ],
        distance_quantile=float(getattr(args, 'm5_distance_quantile', 0.90)),
        filter_mode='late_distance',
    )
    state_before_purification = deepcopy(state_table)
    moved_to_cooldown = move_to_cooldown(state_table, set(prototype_flags), current_round=0)
    for sample_id in moved_to_cooldown:
        dynamics.deactivate(sample_id)

    stage3_graphs = materialize_training_graphs(trn_graphs, state_table)
    stage3_loader = DataLoader(stage3_graphs, batch_size=args.batch_size)
    stage3_optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.decay)
    stage3_scheduler = torch.optim.lr_scheduler.StepLR(stage3_optimizer, step_size=50, gamma=0.5)
    stage3_started = time.perf_counter()
    stage3_result = train_model(
        args, model, WeightedLoss(class_prior=prior), stage3_optimizer,
        stage3_scheduler, stage3_loader, test_loader, stage3_graphs, prior, device,
    )
    stage3_runtime = time.perf_counter() - stage3_started

    result = {
        'protocol': 'three_stage_m5_prototype',
        'full_outer_loop': False,
        'dataset': str(args.data),
        'fold': int(args.fold),
        'seed': int(args.seed),
        'm4': m4_summary,
        'admitted_ids': admitted_ids,
        'prototype_flagged_ids': sorted(prototype_flags),
        'cooldown_ids': moved_to_cooldown,
        'evidence': evidence_summary,
        'prototype': prototype_summary,
        'stage1': _stage_artifact(warm_result, warm_runtime, args.epochs),
        'stage2': _stage_artifact(stage2_result, stage2_runtime, args.epochs),
        'stage3': _stage_artifact(stage3_result, stage3_runtime, args.epochs),
        'runtime_seconds': float(time.perf_counter() - started_at),
    }
    (m5_dir / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True), encoding='utf-8')
    return [warm_result, stage2_result, stage3_result]

def train_iterations(args, model, loss_func, test_loader, trn_graphs, prior, device, num_iterations=3):
    if not getattr(args, 'enable_m5', True):
        raise ValueError('This release only supports the three-stage M5 prototype run.')
    return _train_m5_three_stage(args, model, loss_func, test_loader, trn_graphs, prior, device)

def eval_model(model, loader, device):
    
    model.eval()
    y_true, y_pred = [], []
    for data in loader:
        data = data.to(device)
        output = model(data.x, data.edge_index, data.batch)
        y_pred.append(output.argmax(dim=1).cpu())
        y_true.append(_data_target(data).cpu())
    y_true = torch.cat(y_true).numpy()
    y_pred = torch.cat(y_pred).numpy()

    return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average='macro')

@torch.no_grad()
def eval_loss(model, loss_func, loader, device):
    model.eval()
    count_sum, loss_sum = 0, 0
    for data in loader:
        data = data.to(device)
        output = model(data.x, data.edge_index, data.batch)
        loss = loss_func(output, _data_target(data)).item()
        loss_sum += loss * len(data.y)
        count_sum += len(data.y)
    return loss_sum / count_sum
