"""Datasets: the original 12-sentence teaching set and the Rotten Tomatoes movie-review corpus."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# The hand-written examples from the original notebook (Ahmed_6.ipynb), kept for quick demos and tests.
TOY_DATA: list[tuple[str, int]] = [
    ("i love this movie", 1),
    ("this film is amazing", 1),
    ("what a great experience", 1),
    ("i enjoyed the story", 1),
    ("fantastic acting and plot", 1),
    ("this is wonderful", 1),
    ("i hate this movie", 0),
    ("this film is terrible", 0),
    ("what a bad experience", 0),
    ("i disliked the story", 0),
    ("awful acting and plot", 0),
    ("this is horrible", 0),
]

LABELS = {0: "negative", 1: "positive"}

HF_BASE = (
    "https://huggingface.co/api/datasets/cornell-movie-review-data/rotten_tomatoes/parquet/default/{split}/0.parquet"
)
SPLITS = ("train", "validation", "test")
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "rotten_tomatoes"


@dataclass
class Splits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def download(data_dir: Path = DEFAULT_DATA_DIR, force: bool = False) -> Path:
    """Download the three official splits as parquet files (about 0.9 MB in total)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        target = data_dir / f"{split}.parquet"
        if target.exists() and not force:
            continue
        tmp = target.with_suffix(".part")
        try:
            urllib.request.urlretrieve(HF_BASE.format(split=split), tmp)
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"could not download the {split} split: {exc}") from exc
        tmp.replace(target)
    return data_dir


def clean_frame(df: pd.DataFrame, name: str = "data") -> pd.DataFrame:
    """Validate columns and labels, normalise whitespace, drop empty rows and duplicates."""
    missing = {"text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {sorted(missing)}")
    out = df[["text", "label"]].copy()
    out["text"] = out["text"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    out = out[out["text"].str.len() > 0]
    bad = ~out["label"].isin([0, 1])
    if bad.any():
        raise ValueError(f"{name}: {int(bad.sum())} rows have labels outside {{0, 1}}")
    out["label"] = out["label"].astype(int)
    return out.drop_duplicates(subset="text").reset_index(drop=True)


def load_splits(data_dir: Path = DEFAULT_DATA_DIR) -> tuple[Splits, dict]:
    """Load, clean and de-leak the splits.

    Any training sentence that also appears in validation or test is removed from
    training, so evaluation never scores text the model has already seen.
    """
    frames = {}
    for split in SPLITS:
        path = data_dir / f"{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run `python -m sentiment_nlp.train --download` first")
        frames[split] = clean_frame(pd.read_parquet(path), split)

    held_out = set(frames["validation"]["text"]) | set(frames["test"]["text"])
    overlap = frames["train"]["text"].isin(held_out)
    report = {
        "rows_after_cleaning": {k: len(v) for k, v in frames.items()},
        "train_rows_removed_for_overlap": int(overlap.sum()),
        "val_test_overlap": len(set(frames["validation"]["text"]) & set(frames["test"]["text"])),
    }
    frames["train"] = frames["train"][~overlap].reset_index(drop=True)
    return Splits(**frames), report
