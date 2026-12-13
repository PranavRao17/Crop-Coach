"""Baseline: L2-regularized linear ranker on handcrafted features. Plus plain Ridge as a reference.

Linear ranker: score s = w . z, where z is the standardized feature vector of a crop. Trained with
the pairwise logistic (RankNet) loss on same-photo pairs: for a pair where crop i beats crop j,
loss = log(1 + exp(-(s_i - s_j))) = log(1 + exp(-w . (z_i - z_j))). That is exactly logistic
regression without an intercept on the difference z_i - z_j with label 1. Half the pairs are
flipped (z_j - z_i, label 0) so both classes appear; the loss is unchanged. C = 1 / L2 strength.

Ridge (reference only): predicts each crop's MOS directly with squared error, ignoring that only
the order within a photo matters. Shows what the ranking loss adds.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from cropcoach.features import FEATURE_NAMES, extract
from cropcoach.pairs import sample_pairs


def pair_differences(Z_list: list[np.ndarray], mos_list: list[np.ndarray], pairs_per_photo: int,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Standardized feature differences of sampled same-photo pairs, with half flipped.

    Returns (D, y): D[k] = z_better - z_worse with y = 1, or the reverse with y = 0.
    """
    rng = np.random.default_rng(seed)
    diffs = []
    for Z, mos in zip(Z_list, mos_list):
        p = sample_pairs(mos, pairs_per_photo, rng)
        diffs.append(Z[p[:, 0]] - Z[p[:, 1]])
    D = np.vstack(diffs)
    y = np.ones(len(D), dtype=int)
    flip = rng.random(len(D)) < 0.5
    D[flip] *= -1
    y[flip] = 0
    return D, y


class _FeatureScorer:
    """Shared parts: standardize features with a scaler fit on training crops only (rule 2)."""

    scaler: StandardScaler

    def fit_scaler(self, X_train: np.ndarray):
        self.scaler = StandardScaler().fit(X_train)
        return self

    def score_features(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def score(self, image, boxes: np.ndarray) -> np.ndarray:
        return self.score_features(extract(image, boxes))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path):
        return joblib.load(path)


class LinearRanker(_FeatureScorer):
    def __init__(self, C: float = 1.0):
        self.C = C

    def fit_pairs(self, D: np.ndarray, y: np.ndarray):
        """Fit on precomputed standardized pair differences (see pair_differences)."""
        # sklearn >= 1.10 names the L2 strength alpha = 1 / C (same model as the classic C)
        self.clf = LogisticRegression(alpha=1 / self.C, fit_intercept=False, max_iter=2000, tol=1e-6).fit(D, y)
        return self

    @property
    def weights(self) -> dict[str, float]:
        """Weight per standardized feature: the change in score for +1 standard deviation."""
        return dict(zip(FEATURE_NAMES, self.clf.coef_[0]))

    def score_features(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.transform(X) @ self.clf.coef_[0]


class RidgeScorer(_FeatureScorer):
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, Z: np.ndarray, mos: np.ndarray):
        """Fit on standardized features of all training crops, predicting MOS."""
        self.reg = Ridge(alpha=self.alpha).fit(Z, mos)
        return self

    @property
    def weights(self) -> dict[str, float]:
        return dict(zip(FEATURE_NAMES, self.reg.coef_))

    def score_features(self, X: np.ndarray) -> np.ndarray:
        return self.reg.predict(self.scaler.transform(X))
