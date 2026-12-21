# Sentiment Analysis with NLP: an LSTM That Shows Its Reasoning

**English** · [العربية](README.ar.md)

A complete sentiment-analysis pipeline built from first principles in PyTorch: tokenizer, vocabulary, encoding, an Embedding → LSTM → Linear classifier, and a classical TF-IDF baseline to keep it honest. The trained model runs directly in the browser, where it reads a sentence word by word and shows how each word moves its verdict.

**Live demo:** [aahmed339.github.io/sentiment-analysis-nlp](https://aahmed339.github.io/sentiment-analysis-nlp/)

![Sentiment Reading Tape: the LSTM reads a mixed review and flips to positive at the end](assets/screenshots/demo-en.png)

## Business problem

Teams that collect reviews, survey comments or support feedback need to know not only *whether* a comment is positive or negative but *why*. Black-box scores are hard to trust. This project builds a small, transparent text classifier, measures it against a strong classical baseline on a public benchmark, and exposes the model's word-by-word reasoning so a reader can see where it gets things right and where it fails.

## Objectives

- Turn the original teaching notebook into a tested, reusable Python package.
- Train and evaluate on a real benchmark instead of 12 hand-written sentences.
- Compare a from-scratch LSTM with TF-IDF + logistic regression, using the same held-out test set.
- Analyse errors by sentence length and negation, not just overall accuracy.
- Ship an interactive demo that needs no server and keeps all text on the user's device.

## Screenshots

| Arabic interface (RTL) | Negation handling | Mobile |
|---|---|---|
| ![Arabic interface](assets/screenshots/demo-ar.png) | ![Negation example](assets/screenshots/negation-en.png) | ![Mobile layout](assets/screenshots/mobile-en.png) |

## Main features

- **NLP pipeline from scratch:** lower-casing, `n't` → `not` expansion so negation survives tokenization, punctuation removal, frequency-ranked vocabulary with `<PAD>` and `<UNK>`, padding and truncation.
- **Correct sequence handling:** packed sequences, so the classifier reads the last real word rather than trailing padding (the original notebook summarised short sentences with pad tokens).
- **Leakage controls:** vocabulary built from training text only; duplicates removed; any training sentence that also appears in validation or test is dropped (0 found in this corpus).
- **Early stopping** on validation loss, gradient clipping, fixed seeds; two runs give identical metrics.
- **Classical baseline:** TF-IDF unigrams + bigrams with logistic regression, plus its most informative n-grams.
- **Evaluation:** accuracy with 95% bootstrap interval, precision, recall, F1, ROC-AUC, confusion matrices, accuracy by sentence length and with or without negation.
- **Browser demo:** the LSTM is exported as int8 weights (953 KB) and re-implemented in 120 lines of JavaScript. Bilingual English/Arabic interface, RTL layout, mobile layout, loading and error states.

## Technologies

Python 3.10+, PyTorch, scikit-learn, pandas, NumPy, Matplotlib, pytest, Ruff, vanilla JavaScript (ES modules, SVG), GitHub Actions, GitHub Pages.

## Results

Held-out Rotten Tomatoes test split, 1,066 balanced sentences:

| Model | Accuracy (95% CI) | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | **79.1%** (76.5–81.4) | 0.797 | **0.780** | **0.789** | **0.874** |
| LSTM from scratch (596k parameters) | 76.0% (73.6–78.4) | **0.800** | 0.692 | 0.742 | 0.847 |

![Model comparison](reports/figures/model_comparison.png)

### Analytical findings

1. **The classical baseline wins on this data.** With 8,530 training sentences and no pre-trained embeddings, TF-IDF + logistic regression is 3.1 points more accurate than the LSTM and trains in about a second. The LSTM's value here is interpretability of word order, not raw accuracy.
2. **The LSTM is cautious about calling a review positive.** It misses 164 of 533 positive sentences (recall 69%) but is right 80% of the time when it does say positive.
3. **Long sentences hurt the LSTM most.** On sentences of 31+ words (n = 128) its accuracy falls to 65.6%, against 76.6% for the baseline. On 11–20 words it reaches 78.5%.
4. **Negation is harder for both models.** On the 192 test sentences containing a negation, accuracy drops to 73.4% (LSTM) and 77.6% (TF-IDF).
5. **"too" is the strongest negative signal** in the baseline (weight −6.7), ahead of "bad", "dull" and "boring"; it captures complaints such as "too long" or "too slow". "performances", "fun" and "still" are among the strongest positive terms.
6. **The validation curve shows overfitting after epoch 7**, which is where early stopping keeps the weights.
7. **The browser model matches PyTorch:** int8 quantization keeps test accuracy at 76.0%, with a maximum probability difference of 0.012.

| Learning curves | Confusion matrices |
|---|---|
| ![Learning curves](reports/figures/learning_curves.png) | ![Confusion matrices](reports/figures/confusion_matrices.png) |
| **Accuracy by sentence length** | **Most informative n-grams (TF-IDF)** |
| ![Accuracy by length](reports/figures/accuracy_by_length.png) | ![Top n-grams](reports/figures/top_ngrams.png) |

All numbers come from [`reports/metrics.json`](reports/metrics.json), produced by the training script.

## Dataset

[Rotten Tomatoes sentence polarity](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes) (Pang & Lee, ACL 2005): 10,662 short movie-review sentences, balanced, with official splits of 8,530 / 1,066 / 1,066. The test OOV rate against the training vocabulary is 7.9%. The data is downloaded on demand and not committed; see [`data/README.md`](data/README.md). The original 12 example sentences from the notebook are kept in `sentiment_nlp.data.TOY_DATA`.

## Project structure

```
├── Ahmed_6.ipynb              original step-by-step notebook (unchanged)
├── src/sentiment_nlp/
│   ├── text.py                tokenizer, vocabulary, padding
│   ├── data.py                download, validation, de-duplication, leakage checks
│   ├── model.py               packed-sequence LSTM classifier
│   ├── baseline.py            TF-IDF + logistic regression
│   ├── evaluate.py            metrics, bootstrap CI, error slices
│   ├── train.py               training CLI
│   ├── predict.py             inference CLI
│   └── export_web.py          int8 export for the browser
├── docs/                      browser demo (GitHub Pages)
├── reports/                   metrics.json and figures
├── artifacts/                 trained checkpoint
├── scripts/make_figures.py
└── tests/                     pytest suite, including Python/JavaScript parity
```

## Installation and execution

```bash
git clone https://github.com/AAhmed339/sentiment-analysis-nlp.git
cd sentiment-analysis-nlp
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps

# Classify with the included checkpoint
python -m sentiment_nlp.predict "a gorgeous, witty film" "it isn't funny"

# Reproduce training, evaluation, figures and the browser model (about 30 s on a 4-core CPU)
python -m sentiment_nlp.train --download
python scripts/make_figures.py
python -m sentiment_nlp.export_web

# The original 12-sentence demo
python -m sentiment_nlp.train --toy --epochs 40

# Tests and lint
pytest -q
ruff check .

# Run the demo locally
python -m http.server --directory docs 8000
```

## Limitations

- English only, trained on short film-review sentences; other domains need retraining.
- No pre-trained embeddings, so rare words and long contrastive sentences are weak points.
- Sarcasm is not modelled.

## Author

**Ahmed Aljabri**
Data Analytics | Business Intelligence | Artificial Intelligence
[GitHub](https://github.com/AAhmed339) · [Portfolio](https://aahmed339.github.io)
