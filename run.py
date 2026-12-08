"""Train the TF-IDF baseline and compare it with IndoBERT's saved test predictions.

python run.py            (download the data first with: python -m src.data)

IndoBERT is fine-tuned separately on a GPU (indobert/train_indobert.py, e.g. in Google Colab),
which writes results/indobert_test_predictions.csv. Without that file only the baseline is scored.
"""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src import baseline, evaluate  # noqa: E402
from src.data import LABELS, load  # noqa: E402

RESULTS = Path("results")
INDOBERT = RESULTS / "indobert_test_predictions.csv"


def confusion_chart(panels: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8))
    axes = [axes] if len(panels) == 1 else axes
    for ax, (name, cm) in zip(axes, panels.items(), strict=True):
        ax.imshow(cm, cmap="Blues")
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                colour = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, cm[i, j], ha="center", va="center", color=colour, fontsize=11)
        ax.set_xticks(range(len(LABELS)), LABELS)
        ax.set_yticks(range(len(LABELS)), LABELS)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(name, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def score_row(name: str, s: dict, ms: float | None) -> str:
    speed = f"{ms:.2f}" if ms is not None else "n/a"
    return (
        f"| {name} | {s['macro_f1']:.3f} | {s['accuracy']:.3f} | {s['f1_negative']:.3f} "
        f"| {s['f1_neutral']:.3f} | {s['f1_positive']:.3f} | {speed} |"
    )


def main() -> None:
    train, valid, test, counts = load("data")

    model, best_c, c_scores = baseline.tune(train, valid)
    t0 = time.time()
    tfidf_pred = model.predict(test["text"])
    tfidf_ms = (time.time() - t0) / len(test) * 1000
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame({"text": test["text"], "label": test["label"], "pred": tfidf_pred}).to_csv(
        RESULTS / "tfidf_test_predictions.csv", index=False
    )

    majority = train["label"].mode()[0]
    rows = {
        f"Always '{majority}'": (evaluate.scores(test["label"], [majority] * len(test)), None),
        "TF-IDF + logistic regression": (evaluate.scores(test["label"], tfidf_pred), tfidf_ms),
    }
    panels = {"TF-IDF + logistic regression": evaluate.confusion(test["label"], tfidf_pred)}

    lines = [
        "# Results",
        "",
        "## Data",
        f"- Train: {counts['train']:,} texts after dropping {counts['train_duplicates']} repeated "
        f"texts and {counts['train_in_valid_or_test']} that also appear in validation or test",
        f"- Validation: {counts['valid']:,} texts (choosing settings); "
        f"test: {counts['test']} texts",
        "",
        "## TF-IDF baseline: C chosen on validation macro-F1",
        "",
        "| C | " + " | ".join(str(c) for c in c_scores) + " |",
        "|---|" + "---:|" * len(c_scores),
        "| macro-F1 | " + " | ".join(f"{v:.3f}" for v in c_scores.values()) + " |",
        "",
        f"Chosen C = {best_c}.",
        "",
    ]

    if INDOBERT.exists():
        bert = pd.read_csv(INDOBERT)
        if list(bert["text"]) != list(test["text"]):
            raise ValueError(
                "IndoBERT predictions are not for the same test texts, in the same order"
            )
        log = json.loads((RESULTS / "indobert_log.json").read_text(encoding="utf-8"))
        rows["IndoBERT-base, fine-tuned"] = (
            evaluate.scores(test["label"], bert["pred"]),
            log.get("cpu_ms_per_text"),
        )
        panels["IndoBERT-base, fine-tuned"] = evaluate.confusion(test["label"], bert["pred"])
        diff, low, high = evaluate.paired_bootstrap(test["label"], tfidf_pred, bert["pred"])

        both = pd.DataFrame(
            {
                "text": test["text"],
                "label": test["label"],
                "tfidf": tfidf_pred,
                "bert": bert["pred"],
            }
        )
        only_bert = both[(both["bert"] == both["label"]) & (both["tfidf"] != both["label"])]
        only_tfidf = both[(both["tfidf"] == both["label"]) & (both["bert"] != both["label"])]
        neither = both[(both["tfidf"] != both["label"]) & (both["bert"] != both["label"])]
        lines += [
            f"## IndoBERT ({log['model']})",
            f"- Trained on {log['device']} for {log['train_minutes']} min; best epoch "
            f"{log['best_epoch']} of {len(log['history'])} by validation macro-F1 "
            f"({log['best_valid_macro_f1']:.3f})",
            f"- Macro-F1 gain over TF-IDF on test: {diff:+.3f} "
            f"(paired bootstrap 95% CI {low:+.3f} to {high:+.3f})",
            f"- Right only for IndoBERT: {len(only_bert)} texts; right only for TF-IDF: "
            f"{len(only_tfidf)}; wrong for both: {len(neither)}",
            "",
        ]
        RESULTS.joinpath("disagreements.csv").write_text(
            pd.concat(
                [
                    only_bert.assign(case="only IndoBERT right"),
                    only_tfidf.assign(case="only TF-IDF right"),
                    neither.assign(case="both wrong"),
                ]
            ).to_csv(index=False),
            encoding="utf-8",
        )

    lines += [
        "## Test scores",
        "",
        "| Model | Macro-F1 | Accuracy | F1 negative | F1 neutral | F1 positive "
        "| CPU ms per text |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[score_row(name, s, ms) for name, (s, ms) in rows.items()],
        "",
        "## Words that push the baseline hardest towards each label",
        "",
        *[f"- **{lab}**: {', '.join(baseline.top_terms(model, lab, 10))}" for lab in LABELS],
    ]
    report = "\n".join(lines) + "\n"
    print(report)
    Path("report").mkdir(exist_ok=True)
    Path("report/results.md").write_text(report, encoding="utf-8")
    Path("docs").mkdir(exist_ok=True)
    confusion_chart(panels, Path("docs/confusion.png"))
    print("saved report/results.md and docs/confusion.png")


if __name__ == "__main__":
    main()
