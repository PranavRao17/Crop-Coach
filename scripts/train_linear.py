"""Train the baseline linear ranker and the Ridge reference on GAICD train; tune on GAICD val.

  - Features are cached in data/processed/features_<split>.npz (recomputed if the feature list changes).
  - The scaler is fit on training crops only (rule 2).
  - Pairs: up to PAIRS_PER_PHOTO same-photo pairs per training photo with |dMOS| >= 2/7, sampled once
    with a fixed seed, so every C is compared on the same pairs.
  - C (ranker) and alpha (Ridge) are chosen by mean val SRCC, the primary metric: the strongest
    regularization whose SRCC is within SRCC_TOLERANCE of the best (differences smaller than that
    are noise on 200 photos, and the simpler model is preferred).
  - The chosen models are re-checked through evaluate() from the images, saved to models/, and the
    numbers go to results/.

Usage: python scripts/train_linear.py
"""

import numpy as np
import pandas as pd

from cropcoach.data import PROJECT_ROOT, load_split
from cropcoach.evaluate import compare, evaluate, evaluate_scores
from cropcoach.features import FEATURE_NAMES, extract
from cropcoach.models.linear import LinearRanker, RidgeScorer, pair_differences
from cropcoach.pairs import valid_pairs

PAIRS_PER_PHOTO = 300
PAIR_SEED = 0
C_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]
ALPHA_GRID = [1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e5]
SENSITIVITY_PAIRS = [30, 100, 300, 1000, 3000]
SRCC_TOLERANCE = 0.001

CACHE = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "results"
MODELS = PROJECT_ROOT / "models"


def split_features(name, photos):
    """One feature matrix per photo, from the cache when it matches the current photos and features."""
    path = CACHE / f"features_{name}.npz"
    ids = [p.photo_id for p in photos]
    if path.exists():
        c = np.load(path, allow_pickle=False)
        if list(c["photo_ids"]) == ids and list(c["feature_names"]) == FEATURE_NAMES:
            return np.split(c["X"], c["offsets"][1:-1])
    print(f"Computing features for {name} ({len(photos)} photos)...")
    X_list = [extract(p.load_image(), p.boxes) for p in photos]
    offsets = np.cumsum([0] + [len(X) for X in X_list])
    np.savez(path, X=np.vstack(X_list), offsets=offsets, photo_ids=np.array(ids),
             feature_names=np.array(FEATURE_NAMES))
    return X_list


def main():
    train, val = load_split("train"), load_split("val")
    X_tr, X_va = split_features("train", train), split_features("val", val)
    mos_tr = [p.mos for p in train]

    # Scaler fit on training crops only (rule 2); the same scaler is used by every C and by Ridge.
    base = LinearRanker().fit_scaler(np.vstack(X_tr))
    scaler = base.scaler
    Z_tr = [scaler.transform(X) for X in X_tr]
    Z_va = [scaler.transform(X) for X in X_va]
    n_valid = sum(len(valid_pairs(m)) for m in mos_tr)

    def ranker_val(C, n_pairs, seed=PAIR_SEED):
        D, y = pair_differences(Z_tr, mos_tr, n_pairs, seed)
        m = LinearRanker(C).fit_pairs(D, y)
        m.scaler = scaler
        res = evaluate_scores(val, [Z @ m.clf.coef_[0] for Z in Z_va], f"ranker C={C:g}")
        return m, res.summary, len(D)

    # --- tune C ---
    rows, fitted = [], {}
    for C in C_GRID:
        m, s, n_pairs = ranker_val(C, PAIRS_PER_PHOTO)
        fitted[C] = m
        rows.append({"model": "linear ranker", "param": "C", "value": C, **s[["srcc", "top1_quality"]]})
        print(f"ranker C={C:<7g} val SRCC {s['srcc']:.4f}  top-1 {s['top1_quality']:.4f}")
    print(f"(trained on {n_pairs:,} sampled pairs out of {n_valid:,} valid pairs)")
    rc = pd.DataFrame(rows)
    best_C = rc.loc[rc["srcc"] >= rc["srcc"].max() - SRCC_TOLERANCE, "value"].min()  # smallest C = strongest L2
    ranker = fitted[best_C]
    print(f"Chosen C = {best_C:g}")

    # --- does the number of sampled pairs matter? (fixed C, two seeds each) ---
    sens = []
    for n in SENSITIVITY_PAIRS:
        for seed in (0, 1):
            _, s, n_used = ranker_val(best_C, n, seed)
            sens.append({"pairs_per_photo": n, "seed": seed, "n_pairs": n_used,
                         "srcc": s["srcc"], "top1_quality": s["top1_quality"]})
    sens = pd.DataFrame(sens)
    print("\nSensitivity to pairs per photo:\n" + sens.round(4).to_string(index=False))

    # --- Ridge reference ---
    Z_all, mos_all = np.vstack(Z_tr), np.concatenate(mos_tr)
    ridge_fitted = {}
    for a in ALPHA_GRID:
        r = RidgeScorer(a).fit(Z_all, mos_all)
        r.scaler = scaler
        s = evaluate_scores(val, [r.reg.predict(Z) for Z in Z_va], f"ridge alpha={a:g}").summary
        ridge_fitted[a] = r
        rows.append({"model": "ridge", "param": "alpha", "value": a, **s[["srcc", "top1_quality"]]})
        print(f"ridge alpha={a:<7g} val SRCC {s['srcc']:.4f}  top-1 {s['top1_quality']:.4f}")
    tuning = pd.DataFrame(rows)
    rt = tuning[tuning["model"] == "ridge"]
    best_alpha = rt.loc[rt["srcc"] >= rt["srcc"].max() - SRCC_TOLERANCE, "value"].max()  # largest alpha = strongest
    ridge = ridge_fitted[best_alpha]
    print(f"Chosen alpha = {best_alpha:g}")

    # --- final check from images, through the same evaluate() every model uses ---
    final = [evaluate(ranker, val, f"linear ranker (C={best_C:g})"),
             evaluate(ridge, val, f"ridge (alpha={best_alpha:g})")]
    table = compare(final)
    print("\nVal, chosen models (scored from images):\n" + table.round(4).to_string())

    # --- weights ---
    weights = pd.DataFrame({"ranker": ranker.weights, "ridge": ridge.weights})
    weights = weights.reindex(weights["ranker"].abs().sort_values(ascending=False).index)
    print("\nStandardized weights (score change per +1 std of the feature):\n" + weights.round(4).to_string())

    # --- extrapolation check: would the ranker prefer the uncropped photo? (not in GAICD's candidates) ---
    picks_full = []
    for p, X in zip(val, X_va):
        full = extract(p.load_image(), np.array([[0, 0, p.width, p.height]]))
        picks_full.append(ranker.score_features(full)[0] > ranker.score_features(X).max())
    print(f"\nVal photos where the full photo would outscore every GAICD candidate: {np.mean(picks_full):.0%}")

    RESULTS.mkdir(exist_ok=True)
    tuning.to_csv(RESULTS / "val_linear_tuning.csv", index=False)
    sens.to_csv(RESULTS / "val_linear_pairs_sensitivity.csv", index=False)
    table.to_csv(RESULTS / "val_linear.csv", index_label="scorer")
    pd.concat([r.per_photo.assign(scorer=r.name) for r in final]).to_csv(RESULTS / "val_linear_per_photo.csv",
                                                                         index=False)
    weights.to_csv(RESULTS / "linear_weights.csv", index_label="feature")
    ranker.save(MODELS / "linear_ranker.joblib")
    ridge.save(MODELS / "ridge.joblib")
    print("\nSaved models/linear_ranker.joblib, models/ridge.joblib and results/val_linear*.csv")


if __name__ == "__main__":
    main()
