"""Plots of a photo with its candidate crops. Used in notebooks, the final evaluation and the app."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

BEST_COLOR = "#2ca02c"
WORST_COLOR = "#d62728"


def crop(image: Image.Image, box) -> Image.Image:
    """Cut out one (x, y, w, h) box."""
    x, y, w, h = (int(round(v)) for v in box)
    return image.crop((x, y, x + w, y + h))


def show_best_worst(image: Image.Image, boxes: np.ndarray, scores: np.ndarray, k: int = 3,
                    title: str = "") -> plt.Figure:
    """Show the photo with its k best (green) and k worst (red) boxes, plus those crops side by side."""
    order = np.argsort(-scores)
    best, worst = order[:k], order[::-1][:k]

    fig = plt.figure(figsize=(4 + 2.6 * k, 5.5))
    grid = fig.add_gridspec(2, k + 2)
    ax = fig.add_subplot(grid[:, :2])
    ax.imshow(image)
    for idxs, color in ((worst, WORST_COLOR), (best, BEST_COLOR)):
        for i in idxs:
            x, y, w, h = boxes[i]
            ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=2))
    ax.set_title(title or "Best (green) and worst (red) crops")
    ax.axis("off")

    for row, (idxs, label, color) in enumerate(((best, "Best", BEST_COLOR), (worst, "Worst", WORST_COLOR))):
        for col, i in enumerate(idxs):
            a = fig.add_subplot(grid[row, col + 2])
            a.imshow(crop(image, boxes[i]))
            a.set_title(f"{label} {col + 1}: {scores[i]:.2f}", color=color, fontsize=10)
            a.axis("off")
    fig.tight_layout()
    return fig


KIND_COLORS = {"full": "#7f7f7f", "center": "#1f77b4", "thirds": "#ff7f0e", "grid": "#2ca02c"}


def show_candidates(image: Image.Image, boxes: np.ndarray, kinds: list[str], cols: int = 5,
                    title: str = "") -> plt.Figure:
    """Show every candidate crop in a grid, labelled with its kind and its share of the photo's area."""
    rows = int(np.ceil(len(boxes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.4 * rows))
    photo_area = image.size[0] * image.size[1]
    for i, ax in enumerate(np.ravel(axes)):
        ax.axis("off")
        if i >= len(boxes):
            continue
        ax.imshow(crop(image, boxes[i]))
        w, h = boxes[i][2], boxes[i][3]
        ax.set_title(f"{i}: {kinds[i]}  {w * h / photo_area:.0%}  {w / h:.2f}",
                     color=KIND_COLORS.get(kinds[i], "black"), fontsize=9)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
