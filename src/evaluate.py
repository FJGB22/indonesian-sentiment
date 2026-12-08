"""Scores for comparing two classifiers on the same test texts."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.data import LABELS


def scores(y_true, y_pred) -> dict:
    per_class = f1_score(y_true, y_pred, labels=LABELS, average=None)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        **{f"f1_{lab}": float(f) for lab, f in zip(LABELS, per_class, strict=True)},
    }


def confusion(y_true, y_pred) -> np.ndarray:
    """Rows are true labels, columns predicted labels, both in LABELS order."""
    return confusion_matrix(y_true, y_pred, labels=LABELS)


def paired_bootstrap(
    y_true, pred_a, pred_b, n_boot: int = 2_000, level: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Macro-F1 of B minus A, with a percentile interval from resampling the same texts.

    Both models are scored on the same resample each time. Easy and hard texts then cancel out,
    so the interval is much narrower than comparing two separate intervals.
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        f_a = f1_score(y_true[idx], pred_a[idx], labels=LABELS, average="macro", zero_division=0)
        f_b = f1_score(y_true[idx], pred_b[idx], labels=LABELS, average="macro", zero_division=0)
        diffs[i] = f_b - f_a
    point = scores(y_true, pred_b)["macro_f1"] - scores(y_true, pred_a)["macro_f1"]
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(diffs, [tail, 100 - tail])
    return float(point), float(low), float(high)
