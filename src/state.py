from dataclasses import dataclass


UNLABELED = 0
ACCEPTED = 1
COOLDOWN = 2


@dataclass
class SampleState:
    sample_id: int
    pu_y: int
    pseudo_y: int = -1
    pseudo_conf: float = 0.0
    pool_state: int = UNLABELED
    pseudo_round: int = -1
    cooldown_until: int = -1
    accepted_episode: int = -1


__all__ = [
    "UNLABELED",
    "ACCEPTED",
    "COOLDOWN",
    "SampleState",
]
