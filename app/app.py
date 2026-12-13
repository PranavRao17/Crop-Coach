"""Crop Coach demo: upload a photo, see the suggested crop next to the original.

Run:  streamlit run app/app.py
Needs the trained models in models/ (scripts/train_resnet.py, scripts/train_linear.py).
"""

import io

import streamlit as st
from PIL import ImageDraw

from cropcoach.data import PROJECT_ROOT
from cropcoach.imageprep import HEIC_OK, open_upright
from cropcoach.recommend import crop_original, recommend
from cropcoach.viz import crop

MODELS = {
    "ResNet ranker (learned features)": PROJECT_ROOT / "models" / "resnet_ranker.pt",
    "Linear ranker (handcrafted features)": PROJECT_ROOT / "models" / "linear_ranker.joblib",
}
N_ALTERNATIVES = 4
BOX_COLOR = (255, 196, 0)


@st.cache_resource
def load_model(name: str):
    path = MODELS[name]
    if path.suffix == ".pt":
        from cropcoach.models.resnet import ResNetScorer
        return ResNetScorer.load(path)
    from cropcoach.models.linear import LinearRanker
    return LinearRanker.load(path)


def with_box(image, box, width_frac=0.006):
    """A copy of the image with the box outlined."""
    out = image.copy()
    x, y, w, h = box
    lw = max(2, round(width_frac * max(image.size)))
    ImageDraw.Draw(out).rectangle([x, y, x + w - 1, y + h - 1], outline=BOX_COLOR, width=lw)
    return out


def main():
    st.set_page_config(page_title="Crop Coach", layout="wide")
    st.title("Crop Coach")
    st.write("Upload a photo and see how a better crop could frame it.")

    available = [n for n, p in MODELS.items() if p.exists()]
    if not available:
        st.error("No trained models found in models/. Train them first (see README).")
        return
    model_name = st.sidebar.radio("Model", available)
    st.sidebar.caption("Both models score the same ~19 candidate crops; the app shows the highest-scoring one.")

    types = ["jpg", "jpeg", "png"] + (["heic", "heif"] if HEIC_OK else [])
    upload = st.file_uploader("Photo", type=types)
    if upload is None:
        return

    original = open_upright(io.BytesIO(upload.getvalue()))
    with st.spinner("Scoring candidate crops..."):
        rec = recommend(original, load_model(model_name))

    left, right = st.columns(2)
    left.subheader("Original")
    left.image(with_box(rec.image, rec.best), caption="Suggested crop outlined", width="stretch")
    right.subheader("Suggested crop")
    best_full = crop_original(original, rec)
    right.image(crop(rec.image, rec.best), caption=f"{best_full.width} x {best_full.height} px",
                width="stretch")
    buf = io.BytesIO()
    best_full.save(buf, format="JPEG", quality=95)
    right.download_button("Download crop (full resolution)", buf.getvalue(), file_name="cropped.jpg",
                          mime="image/jpeg")

    st.subheader("Other good options")
    cols = st.columns(N_ALTERNATIVES)
    for rank, col in enumerate(cols, start=1):
        if rank < len(rec.boxes):
            col.image(crop(rec.image, rec.boxes[rank]), caption=f"#{rank + 1}", width="stretch")

    center_rank = rec.index_of("center")
    with st.expander("Compare with a plain center crop"):
        c1, c2 = st.columns(2)
        c1.image(crop(rec.image, rec.best), caption="Suggested", width="stretch")
        c2.image(crop(rec.image, rec.boxes[center_rank]),
                 caption=f"Center crop (ranked #{center_rank + 1} of {len(rec.boxes)})", width="stretch")

    x, y, w, h = rec.box_in_original()
    st.caption(f"Suggested box in the original photo: x={x}, y={y}, width={w}, height={h} (model: {model_name})")


main()
