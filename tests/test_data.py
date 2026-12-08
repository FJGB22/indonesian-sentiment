import pandas as pd
import pytest

from src.data import clean_splits, read_split


def frame(rows):
    return pd.DataFrame(rows, columns=["text", "label"])


def test_stray_quote_does_not_merge_rows(tmp_path):
    path = tmp_path / "s.tsv"
    path.write_text('"enak banget\tpositive\npelayanan lambat\tnegative\n', encoding="utf-8")
    df = read_split(path)
    assert len(df) == 2
    assert df["text"][0] == '"enak banget'


def test_unknown_label_is_rejected(tmp_path):
    path = tmp_path / "s.tsv"
    path.write_text("bagus\tpositif\n", encoding="utf-8")
    with pytest.raises(ValueError, match="positif"):
        read_split(path)


def test_clean_splits_removes_repeats_and_leaks():
    train = frame([("a", "positive"), ("a", "positive"), ("b", "negative"), ("c", "neutral")])
    valid = frame([("b", "negative"), ("d", "positive"), ("e", "neutral")])
    test = frame([("c", "neutral"), ("e", "neutral")])
    tr, va, te, counts = clean_splits(train, valid, test)
    assert list(tr["text"]) == ["a"]  # duplicate "a" dropped, "b" and "c" leak into later splits
    assert list(va["text"]) == ["b", "d"]  # "e" is also in test
    assert list(te["text"]) == ["c", "e"]  # test is never changed
    assert counts["train_duplicates"] == 1
    assert counts["train_in_valid_or_test"] == 2
