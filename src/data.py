"""Download, read and de-duplicate the SmSA sentiment dataset from IndoNLU."""

import csv
import urllib.request
from pathlib import Path

import pandas as pd

BASE_URL = (
    "https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/smsa_doc-sentiment-prosa/"
)
FILES = {
    "train": "train_preprocess.tsv",
    "valid": "valid_preprocess.tsv",
    "test": "test_preprocess.tsv",
}
LABELS = ["negative", "neutral", "positive"]  # fixed order for every model and every chart


def download(dest: str | Path = "data") -> None:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        target = dest / name
        if not target.exists():
            urllib.request.urlretrieve(BASE_URL + name, target)
            print(f"downloaded {target}")


def read_split(path: str | Path) -> pd.DataFrame:
    # QUOTE_NONE: reviews contain stray quote marks; letting pandas treat them as quoting would
    # silently glue several reviews into one row.
    df = pd.read_csv(
        path, sep="\t", header=None, names=["text", "label"], quoting=csv.QUOTE_NONE, dtype=str
    )
    unknown = set(df["label"]) - set(LABELS)
    if unknown or df["text"].isna().any():
        raise ValueError(f"{Path(path).name}: bad rows (labels {sorted(unknown)})")
    return df


def clean_splits(
    train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Drop repeated texts, and any training or validation text that also appears in a later split.

    A sentence seen in training and graded again in test measures memory, not understanding,
    and inflates every model's score by the same amount, hiding real differences.
    """
    counts = {"train_in": len(train), "valid_in": len(valid), "test": len(test)}
    test = test.reset_index(drop=True)
    valid = valid.drop_duplicates("text")
    valid = valid[~valid["text"].isin(test["text"])].reset_index(drop=True)
    train = train.drop_duplicates("text")
    counts["train_duplicates"] = counts["train_in"] - len(train)
    held_out = set(valid["text"]) | set(test["text"])
    leaked = train["text"].isin(held_out)
    counts["train_in_valid_or_test"] = int(leaked.sum())
    train = train[~leaked].reset_index(drop=True)
    counts["train"], counts["valid"] = len(train), len(valid)
    return train, valid, test, counts


def load(data_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    data_dir = Path(data_dir)
    splits = [read_split(data_dir / FILES[s]) for s in ("train", "valid", "test")]
    return clean_splits(*splits)


if __name__ == "__main__":
    download()
