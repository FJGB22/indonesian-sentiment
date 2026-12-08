"""TF-IDF features and a linear classifier: the model IndoBERT has to beat."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

C_GRID = [1, 2, 4, 8, 16, 32, 64]


def build(c: float = 4.0) -> Pipeline:
    features = FeatureUnion(
        [
            # Words and word pairs catch phrases such as "tidak enak", where the pair means
            # the opposite of its second word.
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            # Character pieces within words survive informal spelling ("enaaak", "bgt", "gk").
            (
                "chars",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True
                ),
            ),
        ]
    )
    # class_weight="balanced": neutral is only ~10% of training texts; without it the model
    # learns that guessing positive or negative is almost always right.
    clf = LogisticRegression(C=c, class_weight="balanced", max_iter=3_000)
    return Pipeline([("features", features), ("clf", clf)])


def tune(train, valid) -> tuple[Pipeline, float, dict]:
    """Pick C by macro-F1 on the validation split; the test split is not touched here."""
    scores = {}
    for c in C_GRID:
        model = build(c).fit(train["text"], train["label"])
        scores[c] = f1_score(valid["label"], model.predict(valid["text"]), average="macro")
    best = max(scores, key=scores.get)
    return build(best).fit(train["text"], train["label"]), best, scores


def top_terms(model: Pipeline, label: str, n: int = 10) -> list[str]:
    """Word features that push hardest towards `label` (character pieces are skipped)."""
    # FeatureUnion prefixes every name with its part: "words__tidak enak", "chars__ ena".
    names = model.named_steps["features"].get_feature_names_out()
    clf = model.named_steps["clf"]
    row = clf.coef_[list(clf.classes_).index(label)]
    ranked = [names[i] for i in np.argsort(-row)]
    return [name.removeprefix("words__") for name in ranked if name.startswith("words__")][:n]
