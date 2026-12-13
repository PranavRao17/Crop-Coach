"""Paired comparison of two scorers across photos (one value per photo per scorer).

Used in step 7 (on val, informational) and step 8 (on our test set, the reported test). The unit
is the photo, not the crop: crops of one photo are not independent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def paired_comparison(a: pd.DataFrame, b: pd.DataFrame, metric: str, n_boot: int = 10_000,
                      seed: int = 0) -> dict:
    """Compare metric between scorer A and B on the photos both have a value for.

    Returns mean difference (A - B), its 95% bootstrap confidence interval (resampling photos),
    the share of photos where A is better / tied / worse, and the Wilcoxon signed-rank p-value
    (two-sided; ties with zero difference are dropped, the standard "wilcox" handling).
    """
    m = a[["photo_id", metric]].merge(b[["photo_id", metric]], on="photo_id", suffixes=("_a", "_b")).dropna()
    d = (m[f"{metric}_a"] - m[f"{metric}_b"]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    nonzero = d[d != 0]
    p = float(wilcoxon(nonzero).pvalue) if len(nonzero) >= 10 else float("nan")
    return {"metric": metric, "n_photos": len(d), "mean_a": float(m[f"{metric}_a"].mean()),
            "mean_b": float(m[f"{metric}_b"].mean()), "mean_diff": float(d.mean()),
            "ci_low": float(np.quantile(boots, 0.025)), "ci_high": float(np.quantile(boots, 0.975)),
            "a_better": float(np.mean(d > 0)), "tied": float(np.mean(d == 0)), "a_worse": float(np.mean(d < 0)),
            "wilcoxon_p": p}
