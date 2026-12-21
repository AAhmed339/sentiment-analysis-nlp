"""Export the trained LSTM to ``docs/model.json`` for the in-browser demo.

Weights are stored as int8 with one scale per row (embedding rows, LSTM gate rows),
which cuts the file to about a quarter of float32 while keeping the predictions
within a small tolerance of PyTorch (checked by ``tests/test_web_parity.py``).
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from .text import tokenize
from .train import ROOT, load_checkpoint


def quantize(w: np.ndarray) -> dict:
    w = np.atleast_2d(np.asarray(w, dtype=np.float32))
    scale = np.abs(w).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8)
    return {
        "shape": list(w.shape),
        "scale": [float(f"{s:.6g}") for s in scale],
        "data": base64.b64encode(q.tobytes()).decode("ascii"),
    }


def dequantize(t: dict) -> np.ndarray:
    q = np.frombuffer(base64.b64decode(t["data"]), dtype=np.int8).astype(np.float32)
    return q.reshape(t["shape"]) * np.asarray(t["scale"], dtype=np.float32)[:, None]


def export(checkpoint: Path, out: Path, metrics_path: Path | None = None) -> dict:
    model, vocab, max_len = load_checkpoint(checkpoint)
    sd = {k: v.numpy() for k, v in model.state_dict().items()}
    payload = {
        "format": "sentiment-nlp-lstm/1",
        "max_len": max_len,
        "hidden_dim": model.config["hidden_dim"],
        "vocab": vocab.to_list(),
        "weights": {
            "embedding": quantize(sd["embedding.weight"]),
            "w_ih": quantize(sd["lstm.weight_ih_l0"]),
            "w_hh": quantize(sd["lstm.weight_hh_l0"]),
            "bias": quantize((sd["lstm.bias_ih_l0"] + sd["lstm.bias_hh_l0"])[None, :]),
            "fc_w": quantize(sd["fc.weight"]),
            "fc_b": quantize(sd["fc.bias"][None, :]),
        },
    }
    if metrics_path and metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        payload["metrics"] = {
            "lstm_accuracy": m["lstm"]["test"]["accuracy"],
            "lstm_f1": m["lstm"]["test"]["f1"],
            "lstm_auc": m["lstm"]["test"]["roc_auc"],
            "tfidf_accuracy": m["tfidf_logreg"]["test"]["accuracy"],
            "test_n": m["lstm"]["test"]["n"],
            "vocab_size": m["vocab_size"],
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")))
    return payload


def numpy_trajectory(payload: dict, text: str) -> list[float]:
    """Reference forward pass, written step by step exactly like ``docs/app.js``."""
    w = {k: dequantize(v) for k, v in payload["weights"].items()}
    stoi = {t: i for i, t in enumerate(payload["vocab"])}
    H = payload["hidden_dim"]
    h, c, out = np.zeros(H, np.float32), np.zeros(H, np.float32), []
    for tok in tokenize(text)[: payload["max_len"]]:
        x = w["embedding"][stoi.get(tok, 1)]
        g = w["w_ih"] @ x + w["w_hh"] @ h + w["bias"][0]
        i, f, gg, o = (
            1 / (1 + np.exp(-g[:H])),
            1 / (1 + np.exp(-g[H : 2 * H])),
            np.tanh(g[2 * H : 3 * H]),
            1 / (1 + np.exp(-g[3 * H :])),
        )
        c = f * c + i * gg
        h = o * np.tanh(c)
        logits = w["fc_w"] @ h + w["fc_b"][0]
        e = np.exp(logits - logits.max())
        out.append(float(e[1] / e.sum()))
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "lstm_sentiment.pt")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "model.json")
    p.add_argument("--metrics", type=Path, default=ROOT / "reports" / "metrics.json")
    args = p.parse_args(argv)
    export(args.checkpoint, args.out, args.metrics)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
