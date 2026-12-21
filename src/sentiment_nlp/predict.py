"""Command-line inference: python -m sentiment_nlp.predict "an absorbing, beautifully acted film" """

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .text import tokenize
from .train import ROOT, load_checkpoint


def predict(text: str, checkpoint: Path = ROOT / "artifacts" / "lstm_sentiment.pt") -> dict:
    model, vocab, max_len = load_checkpoint(checkpoint)
    tokens = tokenize(text)[:max_len]
    if not tokens:
        raise ValueError("the text contains no words to classify")
    trajectory = model.prefix_probabilities(torch.tensor(vocab.encode(tokens))).tolist()
    p = trajectory[-1]
    return {
        "label": "positive" if p >= 0.5 else "negative",
        "p_positive": p,
        "tokens": tokens,
        "unknown": [t for t in tokens if t not in vocab],
        "trajectory": trajectory,
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Classify the sentiment of one or more sentences.")
    p.add_argument("texts", nargs="+")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "lstm_sentiment.pt")
    args = p.parse_args(argv)
    for text in args.texts:
        r = predict(text, args.checkpoint)
        print(f"{r['label'].upper():8s} {r['p_positive']:.3f}  {text}")


if __name__ == "__main__":
    main()
