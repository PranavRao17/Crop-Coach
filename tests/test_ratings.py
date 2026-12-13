"""Ratings storage, ground truth and rater agreement, on made-up ratings in a temporary folder."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from cropcoach import ratings as R
from cropcoach.evaluate import evaluate


def photo(pid="a", n=4):
    boxes = [[0, 0, 100, 80], [10, 8, 80, 64], [0, 0, 60, 60], [40, 20, 60, 60]][:n]
    kinds = ["full", "center", "thirds", "grid"][:n]
    return R.CandidatePhoto(pid, f"{pid}.jpg", 100, 80, boxes, kinds)


def add(tmp_path, rater, pid, values):
    for ci, v in enumerate(values):
        R.append_rating(rater, pid, ci, v, ratings_dir=tmp_path)


def test_append_load_and_latest_wins(tmp_path):
    add(tmp_path, "AB", "a", [1, 2, 3, 4])
    R.append_rating("AB", "a", 0, 5, ratings_dir=tmp_path)  # changes their mind on crop 0
    df = R.load_ratings(tmp_path)
    assert len(df) == 4
    assert df.set_index("crop_index").loc[0, "rating"] == 5


def test_invalid_rating_rejected(tmp_path):
    with pytest.raises(ValueError):
        R.append_rating("AB", "a", 0, 6, ratings_dir=tmp_path)


def test_undo(tmp_path):
    assert not R.undo_last_rating("AB", ratings_dir=tmp_path)
    add(tmp_path, "AB", "a", [1, 2])
    assert R.undo_last_rating("AB", ratings_dir=tmp_path)
    assert list(R.load_ratings(tmp_path)["rating"]) == [1]


def test_clean_rater_id():
    assert R.clean_rater_id("  A.B/../x ") == "ABx"
    assert R.clean_rater_id("   ") == ""


def test_numeric_photo_ids_stay_strings(tmp_path):
    add(tmp_path, "AB", "0123", [3])
    assert R.load_ratings(tmp_path)["photo_id"].iloc[0] == "0123"


def test_progress(tmp_path):
    p = photo()
    for r in ["A", "B", "C", "D"]:
        add(tmp_path, r, "a", [1, 2, 3, 4])
    R.append_rating("E", "a", 0, 3, ratings_dir=tmp_path)
    prog = R.progress([p], R.load_ratings(tmp_path))
    assert prog.loc[0, "min_ratings"] == 4 and prog.loc[0, "complete"]
    prog5 = R.progress([p], R.load_ratings(tmp_path), min_ratings=5)
    assert not prog5.loc[0, "complete"]


def test_load_test_set_mos_and_center(tmp_path):
    p, q = photo("a"), photo("b")
    R.save_candidates([p, q], tmp_path / "cands.json")
    Image.new("RGB", (100, 80)).save(tmp_path / "a.jpg")
    for r, vals in {"A": [1, 2, 3, 5], "B": [1, 4, 3, 5], "C": [2, 3, 3, 4], "D": [2, 3, 3, 4]}.items():
        add(tmp_path / "r", r, "a", vals)
    add(tmp_path / "r", "A", "b", [1, 2, 3, 4])  # photo b has too few raters: left out
    photos = R.load_test_set(ratings_dir=tmp_path / "r", candidates_path=tmp_path / "cands.json",
                             images_dir=tmp_path)
    assert [x.photo_id for x in photos] == ["a"]
    np.testing.assert_allclose(photos[0].mos, [1.5, 3.0, 3.0, 4.5])
    assert photos[0].center_index == 1 and photos[0].full_index == 0
    # works end to end with evaluate(): the scorer gets the 3 crops, not the full photo (box 0)
    class Oracle:
        def score(self, image, boxes):
            assert len(boxes) == 3
            return photos[0].mos[1:]
    res = evaluate(Oracle(), photos)
    assert res.summary["top1_quality"] == 1.0 and res.summary["beats_center"] == 1.0
    assert res.summary["beats_original"] == 1.0  # picks MOS 4.5 vs original's 1.5


def test_agreement_perfect_raters(tmp_path):
    for r in ["A", "B", "C"]:
        add(tmp_path, r, "a", [1, 2, 3, 5])
    per_photo, per_rater = R.agreement([photo()], R.load_ratings(tmp_path))
    assert per_photo.loc[0, "srcc"] == pytest.approx(1.0)
    assert per_photo.loc[0, "top1_quality"] == pytest.approx(1.0)
    assert set(per_rater["rater"]) == {"A", "B", "C"}


def test_agreement_known_values():
    # A vs mean(B, C) = [1.5, 2.5, 3.5]: A's order matches, SRCC 1, A picks crop 2 (best): top-1 1.
    # B = [1,3,3] vs mean(A, C) = [1.5, 2, 3.5]: SRCC with tie, B's tied pick is crop 1 or 2: (1/4 + 1)/2.
    m = pd.DataFrame({"A": [1, 2, 3], "B": [1, 3, 3], "C": [2, 2, 4]}, dtype=float)
    loo = R.leave_one_out_agreement(m).set_index("rater")
    assert loo.loc["A", "srcc"] == pytest.approx(1.0)
    assert loo.loc["A", "top1_quality"] == pytest.approx(1.0)
    assert loo.loc["B", "top1_quality"] == pytest.approx((0.25 + 1.0) / 2)


def test_agreement_ignores_incomplete_raters():
    m = pd.DataFrame({"A": [1, 2, 3], "B": [1, 2, 3], "C": [5, np.nan, 1]}, dtype=float)
    loo = R.leave_one_out_agreement(m)
    assert set(loo["rater"]) == {"A", "B"}


def test_agreement_needs_two_raters():
    m = pd.DataFrame({"A": [1, 2, 3]}, dtype=float)
    assert R.leave_one_out_agreement(m).empty


def test_constant_rater_has_no_srcc():
    m = pd.DataFrame({"A": [3, 3, 3], "B": [1, 2, 3]}, dtype=float)
    loo = R.leave_one_out_agreement(m).set_index("rater")
    assert np.isnan(loo.loc["A", "srcc"])
    assert loo.loc["A", "top1_quality"] == pytest.approx(0.5)  # expected value over all 3 picks
