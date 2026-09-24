import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Batch
from torch.autograd import grad
from copy import deepcopy


class balancedCELoss(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(reduction='none')

    def forward(self, pred, target, reduction='mean'):
        pos_mask = (target == 1)
        unl_mask = (target == 0)

        input_pos = pred[pos_mask]
        input_unl = pred[unl_mask]

        loss_pos = self.ce(input_pos, torch.ones_like(target[pos_mask])) if len(input_pos) > 0 else torch.tensor(0.0)
        loss_unl = self.ce(input_unl, torch.zeros_like(target[unl_mask])) if len(input_unl) > 0 else torch.tensor(0.0)

        full_loss = torch.zeros_like(target, dtype=torch.float, device=target.device)
        full_loss[pos_mask] = loss_pos
        full_loss[unl_mask] = loss_unl

        if reduction == 'none':
            return full_loss
        else:
            return loss_pos.mean() + loss_unl.mean()


class WeightedLoss(nn.Module):

    def __init__(self, class_prior):
        super().__init__()
        self.class_prior = class_prior
        self.ce = nn.CrossEntropyLoss(reduction='none')

    def forward(
        self,
        pred,
        target,
        instance_weight=None,
        pseudo_weight=None,
        is_observed_pos=None,
        reduction='mean',
    ):
        
        pos_mask = (target == 1)
        unl_mask = (target != 1)

                                                                              
        if pseudo_weight is None and is_observed_pos is None:
            input_pos = pred[pos_mask]
            input_unl = pred[unl_mask]
            loss_pos = (
                self.ce(input_pos, torch.ones_like(target[pos_mask]))
                if len(input_pos) > 0 else torch.tensor(0.0)
            )
            loss_unl = (
                self.ce(input_unl, torch.zeros_like(target[unl_mask]))
                if len(input_unl) > 0 else torch.tensor(0.0)
            )
            full_loss = torch.zeros_like(
                target, dtype=torch.float, device=target.device
            )
            full_loss[pos_mask] = loss_pos
            full_loss[unl_mask] = loss_unl
            if reduction == 'none':
                return full_loss
            if reduction == 'mean' and instance_weight is not None:
                weight_pos = (
                    instance_weight[pos_mask]
                    if len(input_pos) > 0 else torch.tensor(0.0)
                )
                weight_unl = (
                    instance_weight[unl_mask]
                    if len(input_unl) > 0 else torch.tensor(0.0)
                )
            else:
                weight_pos = (
                    torch.ones_like(loss_pos)
                    if len(input_pos) > 0 else torch.tensor(0.0)
                )
                weight_unl = (
                    torch.ones_like(loss_unl)
                    if len(input_unl) > 0 else torch.tensor(0.0)
                )
            return (
                (loss_pos * weight_pos).mean()
                + (loss_unl * weight_unl).mean()
            )

        if reduction not in ('mean', 'none'):
            raise ValueError("reduction must be 'mean' or 'none'")

        full_loss = self.ce(pred, target)
        full_weight = torch.ones_like(full_loss)
        if instance_weight is not None:
            instance_weight = instance_weight.to(
                device=target.device,
                dtype=full_loss.dtype,
            ).reshape(-1)
            if instance_weight.shape != full_loss.shape:
                raise ValueError('instance_weight must align with target')
            full_weight *= instance_weight
        if pseudo_weight is not None:
            pseudo_weight = pseudo_weight.to(
                device=target.device,
                dtype=full_loss.dtype,
            ).reshape(-1)
            if pseudo_weight.shape != full_loss.shape:
                raise ValueError('pseudo_weight must align with target')
            if torch.any((pseudo_weight < 0) | (pseudo_weight > 1)):
                raise ValueError('pseudo_weight must be in [0, 1]')
            full_weight *= pseudo_weight
        if is_observed_pos is not None:
            is_observed_pos = is_observed_pos.to(
                device=target.device,
                dtype=torch.bool,
            ).reshape(-1)
            if is_observed_pos.shape != full_loss.shape:
                raise ValueError('is_observed_pos must align with target')
            full_weight[is_observed_pos] = 1.0

        weighted_loss = full_loss * full_weight
        if reduction == 'none':
            return weighted_loss

        zero = pred.new_zeros(())
        loss_pos = weighted_loss[pos_mask].mean() if pos_mask.any() else zero
        loss_unl = weighted_loss[unl_mask].mean() if unl_mask.any() else zero
        return loss_pos + loss_unl


def _training_target(data):
    return data.train_y if hasattr(data, 'train_y') else data.y


def compute_instance_weights(model, loss_func, train_dataset, device, class_prior, lr=0.01, hop_weights=None):

    model.eval()

    for i, data in enumerate(train_dataset):
        data.idx = data.sample_id.clone() if hasattr(data, 'sample_id') else torch.tensor(i)

    full_batch = Batch.from_data_list(train_dataset).to(device)
    train_x = full_batch.x
    train_edge_index = full_batch.edge_index
    train_batch = full_batch.batch
    train_y = _training_target(full_batch)
    has_m4_targets = hasattr(full_batch, 'train_y')
    pseudo_weight = (
        full_batch.pseudo_weight
        if has_m4_targets and hasattr(full_batch, 'pseudo_weight')
        else None
    )
    is_observed_pos = (
        full_batch.is_observed_pos
        if has_m4_targets and hasattr(full_batch, 'is_observed_pos')
        else None
    )

    with torch.no_grad():
        logits = model(train_x, train_edge_index, train_batch, hop_weights=hop_weights)
        probs = torch.softmax(logits, dim=-1)[:, 1]          

    pos_idx = (
        is_observed_pos.bool().nonzero(as_tuple=False).view(-1)
        if is_observed_pos is not None
        else (train_y == 1).nonzero(as_tuple=False).view(-1)
    )
    unl_idx = (train_y == 0).nonzero(as_tuple=False).view(-1)

    num_pos = len(pos_idx)
    neg_scores = probs[unl_idx]
    neg_sorted_idx = torch.argsort(neg_scores)
    sel_neg_idx = unl_idx[neg_sorted_idx[:num_pos]]                      

    val_idx = torch.cat([pos_idx, sel_neg_idx], dim=0)
    val_mask = torch.zeros_like(train_y, dtype=torch.bool)
    val_mask[val_idx] = True

    meta_model = deepcopy(model).to(device)
    meta_model.train()

    pred = meta_model(train_x, train_edge_index, train_batch, hop_weights=hop_weights)
    raw_losses = loss_func(
        pred,
        train_y,
        pseudo_weight=pseudo_weight,
        is_observed_pos=is_observed_pos,
        reduction='none',
    )

    eps = torch.zeros(len(train_dataset), device=device, requires_grad=True)

    weighted_loss = torch.sum(raw_losses * (eps + 1e-12))

    meta_params = list(meta_model.parameters())
    grads = grad(weighted_loss, meta_params, create_graph=True)
    updated_params = [p - lr * g for p, g in zip(meta_params, grads)]

    pred_val = model.parameterized_forward(train_x, train_edge_index, train_batch, updated_params, hop_weights)
    val_loss = loss_func(
        pred_val[val_mask],
        train_y[val_mask],
        pseudo_weight=(
            pseudo_weight[val_mask] if pseudo_weight is not None else None
        ),
        is_observed_pos=(
            is_observed_pos[val_mask] if is_observed_pos is not None else None
        ),
        reduction='mean',
    )

    grad_eps = grad(val_loss, eps, only_inputs=True)[0]

    weights = torch.clamp(-grad_eps, min=0.0)
                                                                         

    weights = (weights / (weights.max() + 1e-12))                       
    weights = (1 - class_prior) + weights * class_prior                        

    for i, data in enumerate(train_dataset):
        is_observed = (
            bool(data.is_observed_pos)
            if hasattr(data, 'train_y') and hasattr(data, 'is_observed_pos')
            else data.y.item() == 1
        )
        if is_observed:
            weights[i] = 1.0

    return weights, val_mask

def compute_hop_weights(model, loss_func, train_dataset, device, val_mask, lr=0.01, instance_weights=None):

    for i, data in enumerate(train_dataset):
        data.idx = data.sample_id.clone() if hasattr(data, 'sample_id') else torch.tensor(i)

    full_batch = Batch.from_data_list(train_dataset).to(device)
    x, edge_index, batch = full_batch.x, full_batch.edge_index, full_batch.batch
    y = _training_target(full_batch)
    has_m4_targets = hasattr(full_batch, 'train_y')
    pseudo_weight = (
        full_batch.pseudo_weight
        if has_m4_targets and hasattr(full_batch, 'pseudo_weight')
        else None
    )
    is_observed_pos = (
        full_batch.is_observed_pos
        if has_m4_targets and hasattr(full_batch, 'is_observed_pos')
        else None
    )
    num_graphs = y.size(0)
    num_layers = model.num_layers

    meta_model = deepcopy(model).to(device)
    meta_model.train()

    hop_weights = torch.zeros((num_graphs, num_layers), device=device, requires_grad=True)

    pred = meta_model(x, edge_index, batch, hop_weights=F.softmax(hop_weights, dim=1))
    if instance_weights is not None:
        loss = loss_func(
            pred,
            y,
            instance_weight=instance_weights,
            pseudo_weight=pseudo_weight,
            is_observed_pos=is_observed_pos,
            reduction='mean',
        )
    else:
        loss = loss_func(
            pred,
            y,
            pseudo_weight=pseudo_weight,
            is_observed_pos=is_observed_pos,
            reduction='mean',
        )

    meta_params = list(meta_model.parameters())
    grads = grad(loss, meta_params, create_graph=True)
    updated_params = [p - lr * g for p, g in zip(meta_params, grads)]

    pred_val = model.parameterized_forward(x, edge_index, batch, updated_params)
    val_loss = loss_func(
        pred_val[val_mask],
        y[val_mask],
        pseudo_weight=(
            pseudo_weight[val_mask] if pseudo_weight is not None else None
        ),
        is_observed_pos=(
            is_observed_pos[val_mask] if is_observed_pos is not None else None
        ),
        reduction='mean',
    )

    grad_eps = grad(val_loss, hop_weights, only_inputs=True)[0]

    weights = torch.clamp(-grad_eps*10, min=0.0)
    weights = F.softmax(weights.detach(), dim=1)

    return weights
