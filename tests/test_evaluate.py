import numpy as np
import pytest

from src import evaluate

Y = ["positive", "positive", "negative", "neutral", "negative", "neutral", "negative"]
P = ["positive", "negative", "negative", "neutral", "negative", "positive", "negative"]


def test_scores_by_hand():
    s = evaluate.scores(Y, P)
    # negative: precision 3/4, recall 3/3 -> F1 6/7; neutral: 1/1, 1/2 -> 2/3;
    # positive: 1/2, 1/2 -> 1/2. Macro-F1 is their plain average, not weighted by class size.
    assert s["f1_negative"] == pytest.approx(6 / 7)
    assert s["f1_neutral"] == pytest.approx(2 / 3)
    assert s["f1_positive"] == pytest.approx(0.5)
    assert s["macro_f1"] == pytest.approx((6 / 7 + 2 / 3 + 1 / 2) / 3)
    assert s["accuracy"] == pytest.approx(5 / 7)


def test_confusion_rows_are_true_labels():
    cm = evaluate.confusion(Y, P)
    # Order: negative, neutral, positive. The positive text predicted negative sits in row 2, col 0.
    assert cm[2, 0] == 1
    assert cm.sum() == len(Y)


def test_paired_bootstrap_identical_models_is_zero():
    diff, low, high = evaluate.paired_bootstrap(Y, P, P, n_boot=200)
    assert diff == low == high == 0


def test_paired_bootstrap_detects_a_clearly_better_model():
    rng = np.random.default_rng(0)
    labels = np.array(["negative", "neutral", "positive"])
    y = rng.choice(labels, 400)
    good = y.copy()
    bad = np.where(rng.random(400) < 0.4, rng.choice(labels, 400), y)
    diff, low, high = evaluate.paired_bootstrap(y, bad, good, n_boot=300, seed=1)
    assert diff > 0 and low > 0 and low <= diff <= high
    assert (diff, low, high) == evaluate.paired_bootstrap(y, bad, good, n_boot=300, seed=1)
