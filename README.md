# Indonesian sentiment: is IndoBERT worth it over TF-IDF?

Reviews and comments in informal Indonesian, labelled positive, neutral or negative. A fine-tuned
transformer usually wins on accuracy, but it is far slower and needs a GPU to train. This project
measures how much better IndoBERT really is than a TF-IDF baseline on the same cleaned data, and
what that costs.

> IndoBERT results are added after the fine-tuning run in Google Colab (see *Run*).

## Data

**SmSA** from the [IndoNLU benchmark](https://github.com/IndoNLP/indonlu): comments and reviews from
several Indonesian online platforms, annotated by linguists (Purwarianti and Crisdayanti, 2019).

| Split | Texts | Use |
|---|---:|---|
| Train | 10,919 | fitting (67 repeated texts and 14 that also appear in validation or test removed) |
| Validation | 1,260 | choosing settings: C for TF-IDF, the epoch for IndoBERT |
| Test | 500 | scored once at the end |

Training is 58% positive, 31% negative and only 10% neutral, while test is closer to balanced
(42% / 41% / 18%). Scores are therefore reported as **macro-F1**, the plain average of the three
per-class F1 scores, so the small neutral class counts as much as the others.

## Results so far

| Test (500 texts) | Macro-F1 | Accuracy | F1 negative | F1 neutral | F1 positive | CPU ms per text |
|---|---:|---:|---:|---:|---:|---:|
| Always "positive" | 0.196 | 0.416 | 0.000 | 0.000 | 0.588 | |
| TF-IDF + logistic regression | 0.776 | 0.806 | 0.839 | 0.662 | 0.825 | 0.2 |

- The baseline scored 0.859 on validation but 0.776 on test. Test has almost twice the share of
  neutral texts, and neutral is the class the baseline handles worst (F1 0.66).
- The strongest words for each label show what a bag of words can and cannot do. Word pairs capture
  negation: *tidak enak* (not tasty) is the strongest negative feature, and *tidak kecewa* (not
  disappointed), *tidak mengecewakan* and *tidak mahal* are among the strongest positive ones. The
  neutral list (*jokowi suka*, *demokrat*, *rp*, *resi*) shows the model learning topics, not tone.
- For reference, the IndoNLU paper reports an F1 of 87.73 for IndoBERT-base (phase 1) on SmSA's
  test set, so the expected gap is about 10 points.

## How it is organised

| File | What it does |
|---|---|
| `src/data.py` | downloads SmSA, reads it without letting stray quote marks merge rows, removes repeats and leaks |
| `src/baseline.py` | word 1–2-gram and character 3–5-gram TF-IDF, logistic regression, C tuned on validation |
| `src/evaluate.py` | macro-F1 and per-class F1, confusion matrix, paired bootstrap for the gap between two models |
| `indobert/train_indobert.py` | fine-tunes `indobenchmark/indobert-base-p1` on the same splits; picks the epoch on validation |
| `indobert/run_in_colab.ipynb` | the three cells to run that script on a free Colab GPU |
| `run.py` | trains the baseline, compares it with IndoBERT's saved predictions, writes `report/` and `docs/` |
| `tests/` | 9 tests: data cleaning, hand-checked F1, bootstrap, and the baseline on a hand-written toy corpus |

## Run

    python -m venv .venv
    .venv\Scripts\activate            # Windows
    pip install -r requirements.txt
    python -m src.data                # downloads the three SmSA files into data/
    python -m pytest -q
    python run.py

IndoBERT needs a GPU. Open `indobert/run_in_colab.ipynb` in Google Colab, choose a T4 GPU, run the
cells, and put the two downloaded files in `results/`. `run.py` then adds IndoBERT to the comparison.

## Data license and citation

SmSA is distributed with IndoNLU; see that repository for its license. If you use it, cite
Wilie et al. (2020), *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language
Understanding*, AACL-IJCNLP.
