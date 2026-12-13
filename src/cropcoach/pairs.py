"""Training pairs and the pairwise logistic (RankNet) loss, shared by both models (rule 5).

A pair (i, j) means crop i of a photo was rated higher than crop j of the SAME photo (rule 6).
Pairs whose MOS differ by less than MIN_MOS_DIFF are dropped: each GAICD MOS is the mean of 7
ratings, so a gap under 2/7 is a tie or one rater giving one point more, which is mostly noise.
That keeps 78% of within-photo pairs (step 2 findings).
"""

from __future__ import annotations

import numpy as np

MIN_MOS_DIFF = 2 / 7 - 1e-6  # small tolerance: MOS values are stored rounded


def valid_pairs(mos: np.ndarray, min_diff: float = MIN_MOS_DIFF) -> np.ndarray:
    """All (i, j) with mos[i] - mos[j] >= min_diff, as an (M, 2) int array. i is the better crop."""
    mos = np.asarray(mos, dtype=float)
    diff = mos[:, None] - mos[None, :]
    i, j = np.nonzero(diff >= min_diff)
    return np.stack([i, j], axis=1)


def sample_pairs(mos: np.ndarray, n: int, rng: np.random.Generator,
                 min_diff: float = MIN_MOS_DIFF) -> np.ndarray:
    """Up to n valid pairs of one photo, drawn uniformly without replacement."""
    pairs = valid_pairs(mos, min_diff)
    if len(pairs) <= n:
        return pairs
    return pairs[rng.choice(len(pairs), size=n, replace=False)]


def ranknet_loss(s_better: np.ndarray, s_worse: np.ndarray) -> float:
    """Mean of log(1 + exp(-(s_i - s_j))) over pairs, computed stably."""
    return float(np.mean(np.logaddexp(0.0, -(np.asarray(s_better) - np.asarray(s_worse)))))


def ranknet_loss_torch(s_better, s_worse):
    """Same loss for step 7's network: softplus(-(s_i - s_j)) = log(1 + exp(-(s_i - s_j)))."""
    import torch.nn.functional as F

    return F.softplus(-(s_better - s_worse)).mean()
