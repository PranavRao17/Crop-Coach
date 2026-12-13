"""Compare the ResNet ranker with the linear ranker (and references) on the same 200 GAICD val photos.

Both models score exactly the same candidates through the same evaluate() (rule 4). The paired
test here is informational: val was used to choose C and the epoch. The reported test is step 8.

Usage: python scripts/compare_val.py [--resnet models/resnet_ranker.pt]
Writes results/val_comparison.csv, results/val_comparison_paired.csv, results/val_comparison_per_photo.csv.
"""

import argparse

import pandas as pd

from cropcoach.data import PROJECT_ROOT, load_split
from cropcoach.evaluate import compare, evaluate
from cropcoach.models.linear import LinearRanker, RidgeScorer
from cropcoach.models.reference import CenterScorer, LargestScorer
from cropcoach.models.resnet import ResNetScorer
from cropcoach.stats import paired_comparison

RESULTS = PROJECT_ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resnet", default=str(PROJECT_ROOT / "models" / "resnet_ranker.pt"))
    args = ap.parse_args()

    val = load_split("val")
    resnet = evaluate(ResNetScorer.load(args.resnet), val, "ResNet ranker")
    linear = evaluate(LinearRanker.load(PROJECT_ROOT / "models" / "linear_ranker.joblib"), val, "linear ranker")
    others = [evaluate(RidgeScorer.load(PROJECT_ROOT / "models" / "ridge.joblib"), val, "ridge (reference)"),
              evaluate(LargestScorer(), val, "largest crop (reference)"),
              evaluate(CenterScorer(), val, "center crop (reference)")]
    table = compare([resnet, linear] + others)
    print("Val (200 photos):\n" + table.round(4).to_string())

    paired = pd.DataFrame([paired_comparison(resnet.per_photo, linear.per_photo, m) for m in ("srcc", "top1_quality")])
    print("\nResNet (A) vs linear ranker (B), paired over photos:\n" + paired.round(4).to_string(index=False))

    table.to_csv(RESULTS / "val_comparison.csv", index_label="scorer")
    paired.to_csv(RESULTS / "val_comparison_paired.csv", index=False)
    pd.concat([r.per_photo.assign(scorer=r.name) for r in [resnet, linear] + others]).to_csv(
        RESULTS / "val_comparison_per_photo.csv", index=False)


if __name__ == "__main__":
    main()
