"""Leakage-free, negation-preserving IMDB text sentiment pipeline using TF-IDF (1,2)-grams."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

NEGATION_WORDS = frozenset(
    {
        "no",
        "not",
        "nor",
        "never",
        "neither",
        "none",
        "nothing",
        "nowhere",
        "hardly",
        "barely",
        "scarcely",
        "cannot",
    }
)

# Standard English function words excluding all negation cues
STOPWORDS_NO_NEGATION = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "him",
        "his",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    }
)

CONTRACTION_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bcan['’]t\b"), "cannot"),
    (re.compile(r"\bwon['’]t\b"), "will not"),
    (re.compile(r"\bshan['’]t\b"), "shall not"),
    (re.compile(r"\bn['’]t\b"), " not"),
    (re.compile(r"([a-z]+)n['’]t\b"), r"\1 not"),
)

HTML_TAG_RE = re.compile(r"<[^>]+>")
NON_ALPHA_RE = re.compile(r"[^a-z\s]+")
WHITESPACE_RE = re.compile(r"\s+")


def clean_review_text(text: str, preserve_negations: bool = True) -> str:
    """Normalize an IMDB movie review safely without fusing HTML tags or erasing negations."""
    if not isinstance(text, str):
        return ""

    cleaned = text.lower()
    # Replace HTML tags like <br /><br /> with a space instead of empty string so words never fuse
    cleaned = HTML_TAG_RE.sub(" ", cleaned)

    if preserve_negations:
        for pattern, repl in CONTRACTION_PATTERNS:
            cleaned = pattern.sub(repl, cleaned)

    cleaned = NON_ALPHA_RE.sub(" ", cleaned)
    tokens = WHITESPACE_RE.sub(" ", cleaned).strip().split()

    if preserve_negations:
        kept = [tok for tok in tokens if tok in NEGATION_WORDS or tok not in STOPWORDS_NO_NEGATION]
    else:
        legacy_stop = (
            STOPWORDS_NO_NEGATION
            | NEGATION_WORDS
            | {
                "did",
                "do",
                "does",
                "wasn",
                "don",
                "didn",
                "isn",
                "aren",
                "weren",
                "couldn",
                "wouldn",
                "shouldn",
                "won",
                "t",
            }
        )
        kept = [tok for tok in tokens if tok not in legacy_stop]

    return " ".join(kept)


def encode_sentiment_labels(series: pd.Series) -> np.ndarray:
    """Encode string ('positive'/'negative') or numeric (1/0) sentiment labels into binary integers."""
    if pd.api.types.is_string_dtype(series) or series.dtype == object:
        mapped = series.astype(str).str.strip().str.lower().map({"positive": 1, "negative": 0})
        if mapped.isna().any():
            raise ValueError("Sentiment column contains values other than 'positive' and 'negative'.")
        return mapped.astype(int).to_numpy()
    return series.astype(int).to_numpy()


def build_sentiment_pipelines(
    max_features: int = 20000,
    ngram_range: Tuple[int, int] = (1, 2),
    preserve_negations: bool = True,
    random_state: int = 42,
) -> Dict[str, Pipeline]:
    """Construct fold-isolated TF-IDF + classifier pipelines for MultinomialNB and LogisticRegression."""
    prep = lambda doc: clean_review_text(doc, preserve_negations=preserve_negations)  # noqa: E731

    def _make_vectorizer() -> TfidfVectorizer:
        return TfidfVectorizer(
            preprocessor=prep,
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-z]{2,}\b",
        )

    return {
        "MultinomialNB": Pipeline(
            steps=[
                ("tfidf", _make_vectorizer()),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        ),
        "LogisticRegression": Pipeline(
            steps=[
                ("tfidf", _make_vectorizer()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.5,
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def evaluate_sentiment_models(
    df: pd.DataFrame,
    text_col: str = "review",
    label_col: str = "sentiment",
    test_size: float = 0.2,
    max_features: int = 20000,
    random_state: int = 42,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Pipeline]]:
    """Split first with stratification, fit fold-isolated pipelines, and return metrics + fitted models."""
    clean_df = df.dropna(subset=[text_col, label_col]).copy()
    X_raw = clean_df[text_col].astype(str).to_numpy()
    y = encode_sentiment_labels(clean_df[label_col])

    X_train, X_test, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipelines = build_sentiment_pipelines(
        max_features=max_features,
        ngram_range=(1, 2),
        preserve_negations=True,
        random_state=random_state,
    )

    metrics: Dict[str, Dict[str, float]] = {}
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        metrics[name] = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "f1": float(f1_score(y_test, preds, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probs)),
        }
    return metrics, pipelines


def predict_review(pipeline: Pipeline, text: str) -> Dict[str, object]:
    """Predict sentiment label and probabilities for a single review string safely."""
    cleaned = clean_review_text(text, preserve_negations=True)
    probs = pipeline.predict_proba([text])[0]
    neg_prob = float(probs[0])
    pos_prob = float(probs[1])
    label = "Positive" if pos_prob >= 0.5 else "Negative"
    return {
        "label": label,
        "probability_positive": round(pos_prob, 4),
        "probability_negative": round(neg_prob, 4),
        "cleaned_text": cleaned,
    }
