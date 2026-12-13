"""Rating page for our test set. Each rater scores every candidate crop 1-5, one at a time.

Run:  streamlit run app/rate.py
Raters on other laptops in the same network:  streamlit run app/rate.py --server.address 0.0.0.0
(then open http://<this laptop's IP>:8501). Each rater's ratings go to data/ratings/<rater>.csv.

Blind: the crop's kind (full, center, thirds, grid) is never shown. Order: every rater gets their
own random photo order and crop order within each photo (fixed per rater ID, so a rater can stop
and resume). A photo's crops come together, because we measure how crops of one photo are ranked.
"""

import zlib

import numpy as np
import streamlit as st
from PIL import Image

from cropcoach.ratings import (TEST_IMAGES_DIR, append_rating, clean_rater_id, load_candidates, load_ratings,
                               undo_last_rating)
from cropcoach.viz import crop

DISPLAY_SIZE = 640
LABELS = {1: "1 · Very poor", 2: "2 · Poor", 3: "3 · OK", 4: "4 · Good", 5: "5 · Excellent"}

INSTRUCTIONS = """
**How to rate.** Each image is a crop of a photo. Rate how good it looks **as a photo, mainly its
framing**: what is included, where the subject sits, how much empty space there is, and whether
anything important is cut off. Ignore the photo's colours, sharpness and subject matter as far as you can.

Several crops of the same photo come in a row: compare them with each other, and **use the whole
1-5 scale**. There are no right answers; go with your first impression (a few seconds each).
"""


def rater_queue(rater: str, photos) -> list[tuple[int, int]]:
    """(photo position, crop index) in this rater's own fixed random order."""
    rng = np.random.default_rng(zlib.crc32(rater.encode()))
    queue = []
    for pi in rng.permutation(len(photos)):
        for ci in rng.permutation(len(photos[pi].boxes)):
            queue.append((int(pi), int(ci)))
    return queue


@st.cache_data
def load_image(name: str) -> Image.Image:
    return Image.open(TEST_IMAGES_DIR / name).convert("RGB")


def main():
    st.set_page_config(page_title="Rate crops", layout="centered")
    st.title("Rate the crops")

    photos = load_candidates()
    if not photos:
        st.error("No test candidates yet. Run `python scripts/make_test_candidates.py` first.")
        return

    rater = clean_rater_id(st.text_input("Your rater ID (initials, e.g. AB)", key="rater_raw"))
    if not rater:
        st.markdown(INSTRUCTIONS)
        st.info("Enter your rater ID to start. Use the same ID if you come back later.")
        return

    ratings = load_ratings()
    mine = ratings[ratings["rater"] == rater]
    done = set(zip(mine["photo_id"].astype(str), mine["crop_index"].astype(int)))
    queue = rater_queue(rater, photos)
    todo = [(pi, ci) for pi, ci in queue if (photos[pi].photo_id, ci) not in done]

    st.progress(1 - len(todo) / len(queue), text=f"{len(queue) - len(todo)} of {len(queue)} crops rated")
    with st.expander("Instructions", expanded=not done):
        st.markdown(INSTRUCTIONS)

    if not todo:
        st.success("All done, thank you!")
        return

    pi, ci = todo[0]
    photo = photos[pi]
    n_left_here = sum(1 for p, _ in todo if p == pi)
    photos_started = len({p for p, _ in queue[: len(queue) - len(todo) + 1]})
    st.caption(f"Photo {photos_started} of {len(photos)} · {n_left_here} crop(s) of this photo left")

    image = crop(load_image(photo.image), photo.boxes[ci])
    image.thumbnail((DISPLAY_SIZE, DISPLAY_SIZE))
    st.image(image)

    cols = st.columns(5)
    for value, col in zip(LABELS, cols):
        if col.button(LABELS[value], key=f"r{value}", use_container_width=True):
            append_rating(rater, photo.photo_id, ci, value)
            st.rerun()

    if done and st.button("Undo last rating"):
        undo_last_rating(rater)
        st.rerun()


main()
