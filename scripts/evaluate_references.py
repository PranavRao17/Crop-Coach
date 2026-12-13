"""Score the reference points (random, center, thirds, largest crop) on GAICD val.

Writes results/val_references.csv (one row per scorer) and results/val_references_per_photo.csv.
The random ranker is averaged over N_SEEDS seeds per photo, because one run is noisy.

Usage: python scripts/evaluate_references.py
"""

import pandas as pd

from cropcoach.data import PROJECT_ROOT, load_split
from cropcoach.evaluate import EvalResult, compare, evaluate
from cropcoach.models.reference import CenterScorer, LargestScorer, RandomScorer, ThirdsScorer

N_SEEDS = 20
OUT = PROJECT_ROOT / "results"


def main():
    photos = load_split("val")

    runs = [evaluate(RandomScorer(seed), photos).per_photo for seed in range(N_SEEDS)]
    random_mean = pd.concat(runs).groupby("photo_id", sort=False).mean().reset_index()
    seed_means = pd.DataFrame([r[["srcc", "top1_quality"]].mean() for r in runs])

    results = [
        EvalResult(f"random (mean of {N_SEEDS} seeds)", random_mean),
        evaluate(CenterScorer(), photos, "center crop (IoU)"),
        evaluate(ThirdsScorer(), photos, "thirds crop (IoU)"),
        evaluate(LargestScorer(), photos, "largest crop"),
    ]
    table = compare(results)
    print(table.round(3).to_string())
    print(f"\nRandom, spread across seeds (std of the 200-photo mean):\n{seed_means.std().round(3).to_string()}")

    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "val_references.csv", index_label="scorer")
    per_photo = pd.concat([r.per_photo.assign(scorer=r.name) for r in results])
    per_photo.to_csv(OUT / "val_references_per_photo.csv", index=False)


if __name__ == "__main__":
    main()
