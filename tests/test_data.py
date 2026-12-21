import pandas as pd
import pytest

from sentiment_nlp.data import clean_frame, load_splits


def test_clean_frame_normalises_and_deduplicates():
    df = pd.DataFrame({"text": ["  good   film ", "good film", "", "bad"], "label": [1, 1, 0, 0]})
    out = clean_frame(df)
    assert out["text"].tolist() == ["good film", "bad"]


def test_clean_frame_rejects_bad_labels_and_columns():
    with pytest.raises(ValueError, match="labels"):
        clean_frame(pd.DataFrame({"text": ["a"], "label": [3]}))
    with pytest.raises(ValueError, match="missing"):
        clean_frame(pd.DataFrame({"sentence": ["a"]}))


def test_load_splits_removes_train_rows_seen_in_test(tmp_path):
    pd.DataFrame({"text": ["shared line", "only train"], "label": [1, 0]}).to_parquet(tmp_path / "train.parquet")
    pd.DataFrame({"text": ["val line"], "label": [1]}).to_parquet(tmp_path / "validation.parquet")
    pd.DataFrame({"text": ["shared line"], "label": [1]}).to_parquet(tmp_path / "test.parquet")
    splits, report = load_splits(tmp_path)
    assert splits.train["text"].tolist() == ["only train"]
    assert report["train_rows_removed_for_overlap"] == 1


def test_load_splits_explains_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="--download"):
        load_splits(tmp_path)
