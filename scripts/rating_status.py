"""Rating progress and rater agreement on our test set.

Usage: python scripts/rating_status.py
Writes results/rater_agreement.csv once every crop has enough ratings.
"""

from cropcoach.data import PROJECT_ROOT
from cropcoach.ratings import MIN_RATINGS, agreement, load_candidates, load_ratings, progress


def main():
    candidates = load_candidates()
    if not candidates:
        print("No test candidates yet. Run scripts/make_test_candidates.py first.")
        return
    ratings = load_ratings()
    prog = progress(candidates, ratings)
    print(f"{len(candidates)} photos, {prog['n_crops'].sum()} crops, {ratings['rater'].nunique()} raters, "
          f"{len(ratings)} ratings")
    print(f"Photos with every crop rated {MIN_RATINGS}+ times: {prog['complete'].sum()} of {len(prog)}")
    print("Ratings per rater:\n" + ratings.groupby("rater").size().to_string() if len(ratings) else "No ratings yet.")

    per_photo, per_rater = agreement(candidates, ratings)
    if per_photo.empty:
        print("\nNo photo has 2 complete raters yet, so agreement can't be computed.")
        return
    print(f"\nRater agreement (each rater vs the mean of the others), {len(per_photo)} photos:")
    print(f"  SRCC          {per_photo['srcc'].mean():.3f}")
    print(f"  Top-1 quality {per_photo['top1_quality'].mean():.3f}")
    print("\nPer rater (a rater far below the rest may have clicked carelessly):")
    print(per_rater.round(3).to_string(index=False))

    if prog["complete"].all():
        out = PROJECT_ROOT / "results" / "rater_agreement.csv"
        per_photo.to_csv(out, index=False)
        print(f"\nSaved {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
