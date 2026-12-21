"""Render the analysis figures in reports/figures from reports/metrics.json and test predictions."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
INK, PAPER, GRID = "#1f1a17", "#fbf7f0", "#e6ded1"
POS, NEG, LSTM_C, TFIDF_C = "#1f6f8b", "#c8553d", "#1f1a17", "#b08d57"

plt.rcParams.update(
    {
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "font.family": "DejaVu Sans",
    }
)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = json.loads((ROOT / "reports" / "metrics.json").read_text())
    preds = np.load(ROOT / "reports" / "test_predictions.npz")

    # 1. Learning curves
    h = m["history"]
    ep = [r["epoch"] for r in h]
    best = m["lstm"]["best_epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, title in ((axes[0], "loss", "Cross-entropy loss"), (axes[1], "acc", "Accuracy")):
        ax.plot(ep, [r[f"train_{key}"] for r in h], color=TFIDF_C, lw=2, label="train")
        ax.plot(ep, [r[f"val_{key}"] for r in h], color=LSTM_C, lw=2, label="validation")
        ax.axvline(best, color=NEG, ls="--", lw=1.2)
        ax.text(best + 0.1, ax.get_ylim()[1], " kept", color=NEG, va="top", fontsize=9)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("epoch")
    axes[0].legend(frameon=False)
    save(fig, "learning_curves.png")

    # 2. Model comparison
    keys = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("roc_auc", "ROC-AUC"),
    ]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for off, (name, color, label) in zip(
        (-0.2, 0.2),
        (("lstm", LSTM_C, "LSTM (from scratch)"), ("tfidf_logreg", TFIDF_C, "TF-IDF + logistic regression")),
    ):
        vals = [m[name]["test"][k] for k, _ in keys]
        bars = ax.bar(x + off, vals, 0.38, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], fontsize=9, padding=2)
    ax.set_xticks(x, [k[1] for k in keys])
    ax.set_ylim(0.5, 0.95)
    ax.set_title(f"Held-out test set (n = {m['lstm']['test']['n']})", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    save(fig, "model_comparison.png")

    # 3. Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8))
    for ax, (name, title) in zip(axes, (("lstm", "LSTM"), ("tfidf_logreg", "TF-IDF + LogReg"))):
        cm = np.array(m[name]["test"]["confusion_matrix"])
        ax.imshow(cm, cmap="Greys", vmin=0, vmax=cm.sum() / 1.3)
        ax.grid(False)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                f"{v}\n{v / cm[i].sum():.0%}",
                ha="center",
                va="center",
                color="white" if v > cm.sum() / 3 else INK,
                fontsize=11,
                fontweight="bold",
            )
        ax.set_xticks([0, 1], ["negative", "positive"])
        ax.set_yticks([0, 1], ["negative", "positive"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(title, loc="left", fontweight="bold")
    save(fig, "confusion_matrices.png")

    # 4. ROC
    fig, ax = plt.subplots(figsize=(5, 4.4))
    for name, color, label in (("lstm", LSTM_C, "LSTM"), ("tfidf", TFIDF_C, "TF-IDF + LogReg")):
        fpr, tpr, _ = roc_curve(preds["y"], preds[name])
        key = "lstm" if name == "lstm" else "tfidf_logreg"
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{label}  AUC {m[key]['test']['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], color=GRID, ls="--")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("ROC curve", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "roc_curves.png")

    # 5. Accuracy by sentence length
    buckets = list(m["lstm"]["test"]["accuracy_by_length"])
    x = np.arange(len(buckets))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for off, (name, color, label) in zip(
        (-0.2, 0.2), (("lstm", LSTM_C, "LSTM"), ("tfidf_logreg", TFIDF_C, "TF-IDF + LogReg"))
    ):
        vals = [m[name]["test"]["accuracy_by_length"][b]["accuracy"] for b in buckets]
        bars = ax.bar(x + off, vals, 0.38, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in vals], fontsize=9, padding=2)
    ns = [m["lstm"]["test"]["accuracy_by_length"][b]["n"] for b in buckets]
    ax.set_xticks(x, [f"{b} words\nn={n}" for b, n in zip(buckets, ns)])
    ax.set_ylim(0.5, 0.95)
    ax.set_title("Accuracy by sentence length", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    save(fig, "accuracy_by_length.png")

    # 6. Most informative n-grams
    terms = m["tfidf_logreg"]["top_terms"]
    neg = terms["negative"][:12][::-1]
    pos = terms["positive"][:12][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, rows, color, title in (
        (axes[0], neg, NEG, "Pushes toward negative"),
        (axes[1], pos, POS, "Pushes toward positive"),
    ):
        ax.barh([r[0] for r in rows], [abs(r[1]) for r in rows], color=color)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("|logistic-regression weight|")
        ax.grid(axis="y", visible=False)
    save(fig, "top_ngrams.png")
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
