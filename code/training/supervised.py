"""Supervised warm-start positions mixed into self-play training batches (SupervisedMixConfig).

Uses the warm start's own game-level train / validation split (warmstart.split_by_game with a fresh
np.random.default_rng(train.seed), as in warmstart.train), so the validation games were never trained on.
"""
import numpy as np
import torch

from config import Config
from training.losses import one_hot_target
from training.replay_buffer import decompress_planes


class SupervisedData:
    def __init__(self, cfg: Config):
        from warmstart import split_by_game
        sc = cfg.supervised
        self.cfg = sc
        self.n_moves = cfg.model.n_moves
        d = np.load(cfg.paths.warmstart_dataset)
        self.planes = d["planes"]
        self.human = d["moves"].astype(np.int64)
        self.sf_move = d["sf_move"].astype(np.int64)
        if sc.policy_target == "human":
            self.moves = self.human
        elif sc.policy_target == "stockfish":   # no Stockfish move (e.g. mate on board): the human move
            self.moves = np.where(self.sf_move >= 0, self.sf_move, self.human)
        else:
            raise ValueError(f"unknown supervised.policy_target {sc.policy_target!r}")
        self.value = (sc.sf_value_weight * d["sf_value"] + (1 - sc.sf_value_weight) * d["result"]).astype(np.float32)
        self.val, self.train = split_by_game(d, len(self.value), cfg.warmstart.val_fraction,
                                             np.random.default_rng(cfg.train.seed))
        # fixed validation subset, the same at every evaluation
        n_val = min(sc.val_positions, len(self.val))
        self.val_subset = np.sort(np.random.default_rng([cfg.train.seed, 7]).choice(self.val, n_val, replace=False))
        print(f"Supervised data: {len(self.train)} train / {len(self.val)} val positions "
              f"({cfg.paths.warmstart_dataset.name}, policy target {sc.policy_target})")

    def fraction(self, step: int) -> float:
        """Share of a batch from this data at global training step `step` (linear decay)."""
        sc = self.cfg
        if sc.decay_steps <= 0:
            return sc.fraction
        t = min(step / sc.decay_steps, 1.0)
        return sc.fraction + t * (sc.final_fraction - sc.fraction)

    def sample(self, n: int, rng: np.random.Generator):
        """n positions: (planes float32, dense one-hot policy target, value target)."""
        ix = np.sort(self.train[rng.integers(0, len(self.train), size=n)])
        return decompress_planes(self.planes[ix]), one_hot_target(self.moves[ix], self.n_moves), self.value[ix]

    def evaluate(self, net, device) -> dict:
        """Held-out metrics (warmstart.evaluate): policy loss vs the human move, move accuracies, value MSE."""
        if not len(self.val_subset):
            return {}
        from warmstart import evaluate
        m = evaluate(net, self.planes, self.human, self.sf_move, self.value, self.val_subset, device)
        return {f"supervised_val/{k}": v for k, v in m.items()}


def mixed_batch(buffer, sup: SupervisedData, batch_size: int, step: int, rng: np.random.Generator, n_moves: int):
    """A training batch from the replay buffer plus, if `sup` is given, round(fraction * batch_size)
    supervised positions. Returns planes, dense policy target, value target, {"selfplay"/"supervised": mask}."""
    from training.losses import dense_policy_target
    n_sup = 0 if sup is None else int(round(sup.fraction(step) * batch_size))
    planes, pi, pp, value = buffer.sample(batch_size - n_sup, rng)
    target = dense_policy_target(pi, pp, n_moves)
    is_sup = np.zeros(batch_size, dtype=bool)
    if n_sup:
        s_planes, s_target, s_value = sup.sample(n_sup, rng)
        planes = np.concatenate([planes, s_planes])
        target = torch.cat([target, s_target])
        value = np.concatenate([value, s_value])
        is_sup[batch_size - n_sup:] = True
    groups = {} if sup is None else {"selfplay": ~is_sup, "supervised": is_sup}
    return planes, target, value, groups
