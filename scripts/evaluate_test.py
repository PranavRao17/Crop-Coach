"""Step 8: final evaluation on our rated test set. Run once.

Both models and the reference points score the same 9 crops per photo (the uncropped photo is never a
candidate). The ceiling is rater agreement over the same 9 crops. Paired test: ResNet vs linear ranker
on the two primary metrics, across photos.

Usage: python scripts/evaluate_test.py        (refuses to run again; --force overrides)
Writes results/test_comparison.csv, test_paired.csv, test_per_photo.csv, test_scores.csv and
results/figures/test_examples.png.
"""

import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from cropcoach.data import PROJECT_ROOT
from cropcoach.evaluate import EvalResult, compare, evaluate_scores, model_candidates
from cropcoach.models.linear import LinearRanker
from cropcoach.models.reference import CenterScorer, LargestScorer, RandomScorer, ThirdsScorer
from cropcoach.models.resnet import ResNetScorer
from cropcoach.ratings import leave_one_out_agreement, load_candidates, load_ratings, load_test_set, rating_matrix
from cropcoach.stats import paired_comparison

RESULTS = PROJECT_ROOT / "results"
N_RANDOM_SEEDS = 20


def score_all(scorer, photos, images):
    return [np.asarray(scorer.score(images[p.photo_id], p.boxes[model_candidates(p)]), dtype=float) for p in photos]


def ceiling(photos) -> EvalResult:
    """Rater agreement (each rater vs the mean of the others) over the 9 model candidates."""
    ratings, cands = load_ratings(), {c.photo_id: c for c in load_candidates()}
    rows = []
    for p in photos:
        m = rating_matrix(ratings, cands[p.photo_id]).iloc[model_candidates(p)]
        loo = leave_one_out_agreement(m.reset_index(drop=True))
        rows.append({"photo_id": p.photo_id, "n_candidates": len(m),
                     "srcc": loo["srcc"].mean(), "top1_quality": loo["top1_quality"].mean()})
    return EvalResult("raters (ceiling)", pd.DataFrame(rows))


def draw_examples(photos, images, scores, per_photo, path, n=3):
    """Best and worst ResNet picks (by top-1 quality, then SRCC): its crop in green, the raters' favourite in white."""
    order = per_photo.sort_values(["top1_quality", "srcc"], ascending=False)["photo_id"].tolist()
    picks = order[:n] + order[-n:]
    by_id = {p.photo_id: p for p in photos}
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 9))
    for ax, pid in zip(axes.ravel(), picks):
        p, s = by_id[pid], scores[pid]
        keep = model_candidates(p)
        mos = p.mos[keep]
        ax.imshow(images[pid])
        for idx, color, style in ((int(np.argmax(mos)), "white", "--"), (int(np.argmax(s)), "lime", "-")):
            x, y, w, h = p.boxes[keep[idx]]
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, lw=3, ls=style))
        row = per_photo.set_index("photo_id").loc[pid]
        ax.set_title(f"{pid}  pick MOS {mos[np.argmax(s)]:.2f} / best {mos.max():.2f}\n"
                     f"top-1 {row.top1_quality:.2f}, SRCC {row.srcc:.2f}", fontsize=10)
        ax.axis("off")
    fig.suptitle("ResNet on our test set: best (top) and worst (bottom) picks. Green = ResNet, white dashed = raters' best")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="run again although results exist")
    args = ap.parse_args()
    if (RESULTS / "test_comparison.csv").exists() and not args.force:
        sys.exit("Test results already exist: the test set is evaluated once (use --force to overwrite).")

    photos = load_test_set()
    for p in photos:
        p.boxes = np.asarray(p.boxes, dtype=float)
    images = {p.photo_id: p.load_image() for p in photos}
    print(f"Test set: {len(photos)} photos, {len(model_candidates(photos[0]))} model candidates each")

    scorers = {
        "ResNet ranker": ResNetScorer.load(PROJECT_ROOT / "models" / "resnet_ranker.pt"),
        "linear ranker": LinearRanker.load(PROJECT_ROOT / "models" / "linear_ranker.joblib"),
        "center crop (reference)": CenterScorer(),
        "thirds crop (reference)": ThirdsScorer(),
        "largest crop (reference)": LargestScorer(),
    }
    all_scores = {name: score_all(s, photos, images) for name, s in scorers.items()}
    results = [evaluate_scores(photos, all_scores[name], name) for name in scorers]

    runs = [evaluate_scores(photos, score_all(RandomScorer(seed), photos, images), "random").per_photo
            for seed in range(N_RANDOM_SEEDS)]
    random_mean = pd.concat(runs).groupby("photo_id", sort=False).mean().reset_index()
    results.append(EvalResult(f"random (mean of {N_RANDOM_SEEDS} seeds)", random_mean))
    results.append(ceiling(photos))

    table = compare(results)
    print("\nTest set:\n" + table.round(3).to_string())
    resnet, linear = results[0].per_photo, results[1].per_photo
    paired = pd.DataFrame([paired_comparison(resnet, linear, m) for m in ("srcc", "top1_quality")])
    print("\nResNet (A) vs linear ranker (B), paired over photos:\n" + paired.round(4).to_string(index=False))

    table.to_csv(RESULTS / "test_comparison.csv", index_label="scorer")
    paired.to_csv(RESULTS / "test_paired.csv", index=False)
    pd.concat([r.per_photo.assign(scorer=r.name) for r in results]).to_csv(RESULTS / "test_per_photo.csv", index=False)
    rows = []
    for name in ("ResNet ranker", "linear ranker"):
        for p, s in zip(photos, all_scores[name]):
            for idx, score in zip(model_candidates(p), s):
                rows.append({"scorer": name, "photo_id": p.photo_id, "box_index": int(idx),
                             "score": float(score), "mos": float(p.mos[idx])})
    pd.DataFrame(rows).to_csv(RESULTS / "test_scores.csv", index=False)

    (RESULTS / "figures").mkdir(exist_ok=True)
    draw_examples(photos, images, dict(zip([p.photo_id for p in photos], all_scores["ResNet ranker"])),
                  resnet, RESULTS / "figures" / "test_examples.png")
    print("\nSaved results/test_*.csv and results/figures/test_examples.png")


if __name__ == "__main__":
    main()
