# Indonesian sentiment: is IndoBERT worth it over TF-IDF?

Reviews and comments in informal Indonesian, labelled positive, neutral or negative. A fine-tuned
transformer usually wins on accuracy, but it is far slower and needs a GPU to train. This project
measures how much better IndoBERT really is than a TF-IDF baseline on the same cleaned data, and
what that costs.

**Answer: much better, at a real cost.** Fine-tuned IndoBERT reaches macro-F1 **0.921** on the
test set against **0.776** for TF-IDF: a gain of 0.145 (paired bootstrap 95% CI 0.104 to 0.190).
It also takes about **1,000 times longer per text on a CPU** (135 ms against 0.13 ms) and needed
12 minutes on a T4 GPU to train, where the baseline trains on a laptop in seconds.

![Confusion matrices on the 500 test texts](docs/confusion.png)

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

## Results

| Test (500 texts) | Macro-F1 | Accuracy | F1 negative | F1 neutral | F1 positive | CPU ms per text |
|---|---:|---:|---:|---:|---:|---:|
| Always "positive" | 0.196 | 0.416 | 0.000 | 0.000 | 0.588 | |
| TF-IDF + logistic regression | 0.776 | 0.806 | 0.839 | 0.662 | 0.825 | 0.13 |
| **IndoBERT-base, fine-tuned** | **0.921** | **0.938** | **0.964** | **0.855** | **0.943** | 135 |

- **Where the gain comes from.** IndoBERT is right on 77 texts that TF-IDF gets wrong, and wrong on
  only 11 that TF-IDF gets right. 40 of TF-IDF's errors are positive texts called negative; IndoBERT
  makes 6. Short factual sentences are the clearest case: *sekarang lagi musim durian* ("it's durian
  season now") is neutral, but TF-IDF calls it negative.
- **What a bag of words learns.** Word pairs do capture negation: *tidak enak* (not tasty) is the
  strongest negative feature, and *tidak kecewa* (not disappointed) and *tidak mahal* (not expensive)
  are among the strongest positive ones. But the strongest neutral features are topics, not tone
  (*jokowi suka*, *demokrat*, *rp*, *resi*), which is why TF-IDF's neutral F1 is only 0.66.
- **What is still hard.** Neutral is the weakest class for both models (F1 0.86 for IndoBERT), and 14
  of the 20 texts both get wrong are neutral. Praise phrased as a negation also fools both:
  *ayam sama kentang mcd tidak ada yang bisa mengalahkan* ("nothing beats McD's chicken and fries")
  is positive, and both call it negative.
- **Validation and test disagree for TF-IDF** (0.859 against 0.776) more than for IndoBERT (0.914
  against 0.921). Test has almost twice the share of neutral texts, and the baseline handles neutral
  worst.
- **Against the paper.** The IndoNLU paper reports an F1 of 87.73 for IndoBERT-base (phase 1) on
  SmSA's test set; this run scores 92.1. Settings differ (epochs, learning rate, cleaning), and this
  is one run with one seed, so the gap is not evidence of a better method.
- **Training could go further.** Validation macro-F1 rose every epoch (0.886, 0.898, 0.910, 0.914),
  so the fourth and last epoch was chosen; a longer run might add a little more.

**Which to use.** For a dashboard that scores a few thousand reviews a day, IndoBERT's accuracy is
worth the cost: 135 ms per text on a CPU is still under three minutes per thousand reviews. For
filtering millions of texts in real time, or with no GPU to retrain, TF-IDF is the practical first
pass, with IndoBERT on the texts it is least sure about.

## How it is organised

| File | What it does |
|---|---|
| `src/data.py` | downloads SmSA, reads it without letting stray quote marks merge rows, removes repeats and leaks |
| `src/baseline.py` | word 1–2-gram and character 3–5-gram TF-IDF, logistic regression, C tuned on validation |
| `src/evaluate.py` | macro-F1 and per-class F1, confusion matrix, paired bootstrap for the gap between two models |
| `indobert/train_indobert.py` | fine-tunes `indobenchmark/indobert-base-p1` on the same splits; picks the epoch on validation |
| `indobert/run_in_colab.ipynb` | the three cells to run that script on a free Colab GPU |
| `run.py` | trains the baseline, compares it with IndoBERT's saved predictions, writes `report/` and `docs/` |
| `results/` | both models' test predictions, IndoBERT's training log, and every text where they disagree |
| `tests/` | 9 tests: data cleaning, hand-checked F1, bootstrap, and the baseline on a hand-written toy corpus |

## Run

    python -m venv .venv
    .venv\Scripts\activate            # Windows
    pip install -r requirements.txt
    python -m src.data                # downloads the three SmSA files into data/
    python -m pytest -q
    python run.py

IndoBERT's predictions are already in `results/`, so `run.py` reproduces the comparison without a
GPU. To retrain it, open `indobert/run_in_colab.ipynb` in Google Colab, choose a T4 GPU, run the
cells (about 15 minutes), and replace the two files in `results/` with the downloaded ones.

## Data license and citation

SmSA is distributed with IndoNLU; see that repository for its license. If you use it, cite
Wilie et al. (2020), *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language
Understanding*, AACL-IJCNLP.
