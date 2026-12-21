"""Classical baseline: TF-IDF word n-grams + logistic regression."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .text import tokenize


def build_baseline(C: float = 4.0) -> Pipeline:
    # scikit-learn 1.10 renamed the inverse regularisation C to alpha = 1 / C.
    if "alpha" in LogisticRegression().get_params():
        clf = LogisticRegression(alpha=1.0 / C, max_iter=2000)
    else:
        clf = LogisticRegression(C=C, max_iter=2000)
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    tokenizer=tokenize,
                    token_pattern=None,
                    lowercase=False,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("clf", clf),
        ]
    )


def top_terms(pipeline: Pipeline, k: int = 15) -> dict[str, list[tuple[str, float]]]:
    """Strongest positive and negative n-grams by logistic-regression weight."""
    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    coefs = pipeline.named_steps["clf"].coef_[0]
    order = coefs.argsort()
    return {
        "positive": [(str(names[i]), round(float(coefs[i]), 3)) for i in order[::-1][:k]],
        "negative": [(str(names[i]), round(float(coefs[i]), 3)) for i in order[:k]],
    }
