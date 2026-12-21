"""Train and evaluate the LSTM and the TF-IDF baseline on Rotten Tomatoes.

python -m sentiment_nlp.train --download          # full run, writes artifacts/ and reports/
python -m sentiment_nlp.train --toy --epochs 30   # the original 12-sentence demo
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from . import data as data_mod
from .baseline import build_baseline, top_terms
from .evaluate import classification_report
from .model import LSTMSentiment
from .text import Vocab, pad_or_truncate, tokenize

ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab: Vocab, max_len: int):
        self.items = []
        for text, label in zip(texts, labels):
            ids = vocab.encode(tokenize(text))[:max_len] or [vocab.unk_id]
            self.items.append((pad_or_truncate(ids, max_len, vocab.pad_id), len(ids), int(label)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ids, length, label = self.items[idx]
        return torch.tensor(ids), torch.tensor(length), torch.tensor(label)


@torch.no_grad()
def predict_proba(model: LSTMSentiment, loader: DataLoader) -> np.ndarray:
    model.eval()
    probs = [torch.softmax(model(ids, lengths), dim=1)[:, 1] for ids, lengths, _ in loader]
    return torch.cat(probs).numpy()


def run_epoch(model, loader, criterion, optimizer=None) -> tuple[float, float]:
    train = optimizer is not None
    model.train(train)
    total_loss = correct = seen = 0
    for ids, lengths, labels in loader:
        with torch.set_grad_enabled(train):
            logits = model(ids, lengths)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


def train_lstm(train_df, val_df, args) -> tuple[LSTMSentiment, Vocab, list[dict]]:
    vocab = Vocab.build(train_df["text"], min_freq=args.min_freq, max_size=args.max_vocab)
    train_ds = TextDataset(train_df["text"], train_df["label"], vocab, args.max_len)
    val_ds = TextDataset(val_df["text"], val_df["label"], vocab, args.max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256)

    model = LSTMSentiment(len(vocab), args.embed_dim, args.hidden_dim, dropout=args.dropout)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history, best_state, best_loss, patience = [], None, float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        tl, ta = run_epoch(model, train_loader, criterion, optimizer)
        vl, va = run_epoch(model, val_loader, criterion)
        history.append({"epoch": epoch, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va})
        print(f"epoch {epoch:02d}  train loss {tl:.4f} acc {ta:.3f} | val loss {vl:.4f} acc {va:.3f}")
        if vl < best_loss - 1e-4:
            best_loss, best_state, patience = vl, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= args.patience:
                print(f"early stopping: validation loss has not improved for {args.patience} epochs")
                break
    model.load_state_dict(best_state)
    return model, vocab, history


def save_checkpoint(path: Path, model: LSTMSentiment, vocab: Vocab, max_len: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.state_dict(), "config": model.config, "vocab": vocab.to_list(), "max_len": max_len}, path
    )


def load_checkpoint(path: Path) -> tuple[LSTMSentiment, Vocab, int]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = LSTMSentiment(**ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, Vocab(ckpt["vocab"]), ckpt["max_len"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--download", action="store_true", help="download Rotten Tomatoes first")
    p.add_argument("--toy", action="store_true", help="train on the 12 notebook sentences only")
    p.add_argument("--data-dir", type=Path, default=data_mod.DEFAULT_DATA_DIR)
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "lstm_sentiment.pt")
    p.add_argument("--reports", type=Path, default=ROOT / "reports")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--min-freq", type=int, default=2)
    p.add_argument("--max-vocab", type=int, default=12000)
    p.add_argument("--max-len", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    set_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    if args.toy:
        import pandas as pd

        toy = pd.DataFrame(data_mod.TOY_DATA, columns=["text", "label"])
        args.min_freq, args.patience = 1, args.epochs
        model, vocab, history = train_lstm(toy, toy, args)
        for text in ["i love this film", "this movie is horrible", "awful acting", "great story"]:
            p = model.prefix_probabilities(torch.tensor(vocab.encode(tokenize(text))))[-1].item()
            print(f"{text:28s} -> {'POSITIVE' if p >= 0.5 else 'NEGATIVE'} ({p:.2f})")
        return {"history": history}

    if args.download:
        data_mod.download(args.data_dir)
    splits, data_report = data_mod.load_splits(args.data_dir)
    print("data:", json.dumps(data_report))

    t0 = time.time()
    model, vocab, history = train_lstm(splits.train, splits.validation, args)
    lstm_seconds = time.time() - t0
    save_checkpoint(args.out, model, vocab, args.max_len)

    test_loader = DataLoader(
        TextDataset(splits.test["text"], splits.test["label"], vocab, args.max_len), batch_size=256
    )
    lstm_prob = predict_proba(model, test_loader)

    t0 = time.time()
    baseline = build_baseline().fit(splits.train["text"], splits.train["label"])
    base_seconds = time.time() - t0
    base_prob = baseline.predict_proba(splits.test["text"])[:, 1]

    test_tokens = [tokenize(t) for t in splits.test["text"]]
    oov = sum(t not in vocab for toks in test_tokens for t in toks) / sum(len(t) for t in test_tokens)

    metrics = {
        "dataset": "Rotten Tomatoes sentence polarity (Pang & Lee, 2005)",
        "data": data_report,
        "vocab_size": len(vocab),
        "test_oov_rate": oov,
        "lstm": {
            "params": sum(p.numel() for p in model.parameters()),
            "epochs_run": len(history),
            "best_epoch": int(np.argmin([h["val_loss"] for h in history]) + 1),
            "train_seconds": round(lstm_seconds, 1),
            "config": model.config,
            "test": classification_report(splits.test["label"], lstm_prob, splits.test["text"]),
        },
        "tfidf_logreg": {
            "features": len(baseline.named_steps["tfidf"].vocabulary_),
            "train_seconds": round(base_seconds, 1),
            "test": classification_report(splits.test["label"], base_prob, splits.test["text"]),
            "top_terms": top_terms(baseline),
        },
        "history": history,
        "seed": args.seed,
    }
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez_compressed(
        args.reports / "test_predictions.npz", y=splits.test["label"].to_numpy(), lstm=lstm_prob, tfidf=base_prob
    )
    print(
        f"LSTM test accuracy {metrics['lstm']['test']['accuracy']:.4f} | "
        f"TF-IDF test accuracy {metrics['tfidf_logreg']['test']['accuracy']:.4f}"
    )
    return metrics


if __name__ == "__main__":
    main()
