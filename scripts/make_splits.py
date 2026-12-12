"""Write data/processed/splits.json: the photo-level train/val split every other script reads."""

from cropcoach.data import SPLITS_PATH, make_splits

if __name__ == "__main__":
    splits = make_splits()
    for name, ids in splits.items():
        print(f"{name}: {len(ids)} photos")
    print(f"Saved to {SPLITS_PATH}")
