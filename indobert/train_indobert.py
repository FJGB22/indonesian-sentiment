"""Fine-tune IndoBERT on SmSA and save its test predictions. Needs a GPU: run it in Google Colab.

    python indobert/train_indobert.py --out results

Uses the same cleaned splits as the TF-IDF baseline (src.data.load), chooses the epoch by
validation macro-F1, and scores the test split once with that epoch's weights.
"""

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `src` imports from the repo
from src.data import LABELS, load  # noqa: E402

LABEL_ID = {lab: i for i, lab in enumerate(LABELS)}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batches(tokenizer, df: pd.DataFrame, max_len: int, batch_size: int, shuffle: bool):
    enc = tokenizer(list(df["text"]), truncation=True, max_length=max_len)
    items = [
        {"input_ids": ids, "attention_mask": mask, "labels": LABEL_ID[lab]}
        for ids, mask, lab in zip(enc["input_ids"], enc["attention_mask"], df["label"], strict=True)
    ]

    def collate(rows):
        # Pad each batch only to its own longest text; padding everything to max_len wastes
        # most of the compute, since the median review is under 30 words.
        longest = max(len(r["input_ids"]) for r in rows)
        pad = tokenizer.pad_token_id
        return {
            "input_ids": torch.tensor(
                [r["input_ids"] + [pad] * (longest - len(r["input_ids"])) for r in rows]
            ),
            "attention_mask": torch.tensor(
                [r["attention_mask"] + [0] * (longest - len(r["attention_mask"])) for r in rows]
            ),
            "labels": torch.tensor([r["labels"] for r in rows]),
        }

    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, loader, device) -> np.ndarray:
    model.eval()
    probs = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        probs.append(torch.softmax(model(**batch).logits, dim=-1).cpu().numpy())
    return np.concatenate(probs)


def macro_f1(df: pd.DataFrame, probs: np.ndarray) -> float:
    pred = [LABELS[i] for i in probs.argmax(axis=1)]
    return float(f1_score(df["label"], pred, labels=LABELS, average="macro"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results")
    parser.add_argument("--model", default="indobenchmark/indobert-base-p1")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit", type=int, default=0, help="use only N training texts (smoke test)"
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.limit:
        # A full run on CPU takes hours; most likely the Colab runtime has no GPU selected.
        sys.exit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU, then rerun.")
    train, valid, test, counts = load(args.data)
    if args.limit:
        train = train.sample(args.limit, random_state=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # The IndoBERT checkpoint carries a 5-label map from pre-training; naming our three labels
    # replaces it, so the new classifier head has exactly three outputs.
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=LABEL_ID,
    ).to(device)
    if model.config.num_labels != len(LABELS):
        raise RuntimeError(f"model has {model.config.num_labels} outputs, expected {len(LABELS)}")
    train_dl = batches(tokenizer, train, args.max_len, args.batch_size, shuffle=True)
    valid_dl = batches(tokenizer, valid, args.max_len, 64, shuffle=False)
    test_dl = batches(tokenizer, test, args.max_len, 64, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(train_dl) * args.epochs
    # A short warm-up stops the large early gradients from wrecking the pre-trained weights.
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)

    history, best_f1, best_state = [], -1.0, None
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total += loss.item()
        f1 = macro_f1(valid, predict(model, valid_dl, device))
        history.append({"epoch": epoch, "train_loss": total / len(train_dl), "valid_macro_f1": f1})
        print(f"epoch {epoch}: train loss {total / len(train_dl):.4f}, valid macro-F1 {f1:.4f}")
        if f1 > best_f1:
            # Keep the best epoch in memory; later epochs may overfit the small neutral class.
            best_f1, best_state = f1, copy.deepcopy(model.state_dict())
    train_seconds = time.time() - start

    model.load_state_dict(best_state)
    t0 = time.time()
    probs = predict(model, test_dl, device)
    ms_per_text = (time.time() - t0) / len(test) * 1000

    # The baseline runs on a laptop CPU, so time IndoBERT on CPU too for a fair comparison.
    cpu_model = model.to("cpu")
    sample = batches(tokenizer, test.head(100), args.max_len, 64, shuffle=False)
    t0 = time.time()
    predict(cpu_model, sample, torch.device("cpu"))
    cpu_ms_per_text = (time.time() - t0) / 100 * 1000

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    preds = pd.DataFrame(probs, columns=[f"p_{lab}" for lab in LABELS])
    preds.insert(0, "pred", [LABELS[i] for i in probs.argmax(axis=1)])
    preds.insert(0, "label", test["label"].to_numpy())
    preds.insert(0, "text", test["text"].to_numpy())
    preds.to_csv(out / "indobert_test_predictions.csv", index=False)
    log = {
        "model": args.model,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "hyperparameters": {k: v for k, v in vars(args).items() if k not in ("data", "out")},
        "data": counts,
        "history": history,
        "best_epoch": max(history, key=lambda h: h["valid_macro_f1"])["epoch"],
        "best_valid_macro_f1": best_f1,
        "train_minutes": round(train_seconds / 60, 1),
        "test_ms_per_text": round(ms_per_text, 2),
        "cpu_ms_per_text": round(cpu_ms_per_text, 2),
    }
    (out / "indobert_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"best epoch {log['best_epoch']}, valid macro-F1 {best_f1:.4f}; saved to {out}/")


if __name__ == "__main__":
    main()
