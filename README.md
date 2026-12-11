# Crop Coach

Takes a beginner's photo, generates candidate crops, scores each with a model,
and shows the best crop next to the original.

```
photo -> candidate crops (script, no ML) -> score each crop (model) -> best crop
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import cropcoach; print('ok')"
```

## Layout

| Folder | Contents | In Git? |
|---|---|---|
| `data/raw/` | GAICD and our photos, as downloaded. Never edited. | No |
| `data/processed/` | Splits, candidate boxes, cached features. Rebuildable. | No |
| `data/ratings/` | Classmates' ratings of our test crops. | No |
| `src/cropcoach/` | Reusable code: loading, candidates, features, models, evaluation. | Yes |
| `scripts/` | Entry points that produce official results (train, evaluate). | Yes |
| `notebooks/` | Exploration only. Imports from `src/`. | Yes |
| `models/` | Saved checkpoints. | No |
| `results/` | Metrics tables and figures. | Yes |
| `app/` | Streamlit demo and rating page. | Yes |

## Data

- **GAICD**: download it and place it in `data/raw/gaicd/`. Paper: https://arxiv.org/abs/1909.08989
- **Our test set**: photos go in `data/raw/our_photos/`, ratings in `data/ratings/`.
