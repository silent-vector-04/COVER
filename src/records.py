

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from .state import ACCEPTED


@dataclass(frozen=True)
class EpochSchedule:
    

    early_end: int
    mid_epoch: int
    late_epoch: int


def make_epoch_schedule(epochs: int) -> EpochSchedule:
    
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
        raise ValueError("epochs must be a positive integer")
    early_end = max(2, round(0.10 * epochs))
    mid_epoch = max(early_end + 1, round(0.50 * epochs))
    late_epoch = max(mid_epoch + 1, round(0.85 * epochs))
    return EpochSchedule(early_end, mid_epoch, late_epoch)


@dataclass
class DynamicsEpisode:
    

    sample_id: int
    accepted_round: int
    episode_id: int
    pseudo_y: int
    pseudo_conf: float
    prediction_history: list[int] = field(default_factory=list)
    confidence_history: list[float] = field(default_factory=list)
    loss_history: list[float] = field(default_factory=list)
    epoch_history: list[int] = field(default_factory=list)
    learning_time: Optional[int] = None
    mid_embedding: Optional[torch.Tensor] = None
    late_embedding: Optional[torch.Tensor] = None
    gradient_norm: Optional[float] = None
    gradient_source: Optional[str] = None
    gradient_diagnostics: Optional[dict] = None

    def append(
        self,
        epoch: int,
        prediction: int,
        confidence: float,
        loss: float,
        embedding: Optional[torch.Tensor],
        schedule: EpochSchedule,
    ) -> None:
        if self.epoch_history and epoch <= self.epoch_history[-1]:
            raise ValueError("dynamics epochs must be strictly increasing")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("dynamics confidence must be in [0, 1]")
        if not torch.isfinite(torch.tensor(loss)):
            raise ValueError("dynamics loss must be finite")
        self.epoch_history.append(int(epoch))
        self.prediction_history.append(int(prediction))
        self.confidence_history.append(float(confidence))
        self.loss_history.append(float(loss))
        if (
            self.learning_time is None
            and len(self.prediction_history) >= 2
            and self.prediction_history[-1] == self.pseudo_y
            and self.prediction_history[-2] == self.pseudo_y
        ):
                                                                               
            self.learning_time = int(epoch)
        if embedding is not None:
            snapshot = embedding.detach().cpu().clone()
            if not torch.isfinite(snapshot).all():
                raise ValueError("dynamics embedding must be finite")
            if epoch == schedule.mid_epoch:
                self.mid_embedding = snapshot
            if epoch == schedule.late_epoch:
                self.late_embedding = snapshot


class SampleDynamics:
    

    def __init__(self, schedule: EpochSchedule):
        self.schedule = schedule
        self.episodes: Dict[Tuple[int, int], DynamicsEpisode] = {}
        self._active_keys: Dict[int, Tuple[int, int]] = {}
        self._next_episode_id = 0
                                                                            
                                                                             
                                                       
        self.prototype_embeddings: Dict[int, Dict[int, torch.Tensor]] = {}

    def start_episode(
        self,
        sample_id: int,
        accepted_round: int,
        pseudo_y: int,
        pseudo_conf: float,
    ) -> DynamicsEpisode:
        if pseudo_y not in (0, 1):
            raise ValueError("M5 pseudo_y must be binary")
        if not 0.0 <= float(pseudo_conf) <= 1.0:
            raise ValueError("M5 pseudo_conf must be in [0, 1]")
        key = (int(sample_id), self._next_episode_id)
        self._next_episode_id += 1
        episode = DynamicsEpisode(
            sample_id=int(sample_id),
            accepted_round=int(accepted_round),
            episode_id=key[1],
            pseudo_y=int(pseudo_y),
            pseudo_conf=float(pseudo_conf),
        )
        self.episodes[key] = episode
        self._active_keys[int(sample_id)] = key
        return episode

    def active_episode(self, sample_id: int) -> Optional[DynamicsEpisode]:
        key = self._active_keys.get(int(sample_id))
        return None if key is None else self.episodes[key]

    def deactivate(self, sample_id: int) -> None:
        self._active_keys.pop(int(sample_id), None)

    def active_episodes(self) -> list[DynamicsEpisode]:
        return [self.episodes[key] for key in self._active_keys.values()]

    @torch.no_grad()
    def record_epoch(self, model, graphs, state_table, device, epoch: int) -> None:
        
        if epoch < 1:
            raise ValueError("M5 record epoch must be one-based and positive")
        active_ids = {
            sample_id
            for sample_id, state in state_table.items()
            if state.pool_state == ACCEPTED and sample_id in self._active_keys
        }
        if not active_ids:
            return
        was_training = model.training
        model.eval()
        loader = DataLoader(graphs, batch_size=max(1, len(graphs)), shuffle=False)
        seen = set()
        for batch in loader:
            batch = batch.to(device)
            sample_ids = batch.sample_id.detach().cpu().tolist()
            targets = batch.train_y if hasattr(batch, "train_y") else batch.y
            logits, embeddings = model.forward_with_embedding(
                batch.x, batch.edge_index, batch.batch
            )
            probs = torch.softmax(logits, dim=-1)
            per_loss = F.cross_entropy(logits, targets.long(), reduction="none")
            if epoch in (self.schedule.mid_epoch, self.schedule.late_epoch):
                snapshot = self.prototype_embeddings.setdefault(epoch, {})
                for position, sample_id in enumerate(sample_ids):
                    sample_id = int(sample_id)
                    if sample_id in snapshot:
                        raise RuntimeError("M5 duplicate prototype snapshot sample_id")
                    snapshot[sample_id] = embeddings[position].detach().cpu().clone()
            for position, sample_id in enumerate(sample_ids):
                sample_id = int(sample_id)
                if sample_id not in active_ids:
                    continue
                if sample_id in seen:
                    raise RuntimeError("M5 received duplicate sample_id in one epoch")
                seen.add(sample_id)
                episode = self.active_episode(sample_id)
                if episode is None:
                    continue
                episode.append(
                    epoch=epoch,
                    prediction=int(probs[position].argmax().item()),
                    confidence=float(probs[position].max().item()),
                    loss=float(per_loss[position].item()),
                    embedding=embeddings[position],
                    schedule=self.schedule,
                )
        if seen != active_ids:
            missing = sorted(active_ids - seen)
            raise RuntimeError(f"M5 dynamics missed accepted sample_id values: {missing}")
        model.train(was_training)


__all__ = [
    "DynamicsEpisode",
    "EpochSchedule",
    "SampleDynamics",
    "make_epoch_schedule",
]
