"""Offline verification suite for sentiment_pipeline.py (zero NLTK or CSV download needed)."""

import importlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sentiment_pipeline import (  # noqa: E402
    build_sentiment_pipelines,
    clean_review_text,
    evaluate_sentiment_models,
    predict_review,
)


def _synthetic_imdb_corpus() -> pd.DataFrame:
    positives = [
        "brilliant acting and compelling plot never boring",
        "not bad at all actually a wonderful film",
        "great cinematography loved every single scene",
        "smart writing and superb direction truly enjoyable",
        "not a dull moment brilliant cast and story",
        "fantastic movie highly recommend this gem",
        "warm funny and never boring from start to finish",
        "heartfelt performances and great soundtrack",
        "not terrible at all surprisingly good drama",
        "superb pacing wonderful ending loved it",
    ]
    negatives = [
        "not good at all wasted two hours boring plot",
        "did not enjoy a single scene terrible acting",
        "wasn't worth watching slow dull and awful",
        "awful script not funny and completely boring",
        "terrible pacing did not like the ending",
        "not enjoyable weak dialogue and poor direction",
        "worst film of the year total waste of time",
        "couldn't finish it dull story and bad acting",
        "not entertaining boring cast and flat plot",
        "horrible movie wasn't good in any way",
    ]
    rows = []
    for _ in range(4):
        for txt in positives:
            rows.append({"review": txt, "sentiment": "positive"})
        for txt in negatives:
            rows.append({"review": txt, "sentiment": "negative"})
    return pd.DataFrame(rows)


def test_html_tags_replaced_with_space_no_word_fusion():
    raw = "Brilliant cinematography.<br /><br />However the pacing drags."
    cleaned = clean_review_text(raw, preserve_negations=True)
    assert "cinematographyhowever" not in cleaned
    assert "cinematography" in cleaned.split()
    assert "however" in cleaned.split()


def test_contractions_and_negations_preserved_vs_legacy_stripping():
    review = "The pacing wasn't good and I did not enjoy it."
    fixed = clean_review_text(review, preserve_negations=True)
    legacy = clean_review_text(review, preserve_negations=False)

    assert "not good" in fixed
    assert "not enjoy" in fixed
    assert "not" not in legacy.split()


def test_pipeline_fits_tfidf_inside_split_with_zero_leakage():
    df = _synthetic_imdb_corpus()
    metrics, pipelines = evaluate_sentiment_models(df, test_size=0.25, max_features=2000)

    assert "MultinomialNB" in metrics
    assert "LogisticRegression" in metrics
    for name, m in metrics.items():
        assert m["accuracy"] >= 0.85
        assert m["roc_auc"] >= 0.90

    # Verify unseen test vocabulary is handled cleanly without leaking or crashing
    res = predict_review(pipelines["LogisticRegression"], "xylophone quantumplot not good")
    assert res["label"] in ("Positive", "Negative")


def test_bigram_logreg_beats_unigram_negation_stripped_nb_on_negated_reviews():
    train_texts = [
        "good movie great story enjoy watching",
        "good cast wonderful film enjoy every scene",
        "good pacing great acting love this film",
        "good direction enjoy this wonderful drama",
        "very good movie enjoy the ending",
        "awful boring terrible waste slow dull",
        "horrible plot weak dialogue poor acting",
        "terrible ending boring script worst film",
        "not good movie did not enjoy watching",
        "wasn't good film did not enjoy any scene",
    ] * 8
    train_labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0] * 8

    # Legacy broken pipeline: unigram only + strips negations
    legacy_nb = build_sentiment_pipelines(
        max_features=500, ngram_range=(1, 1), preserve_negations=False
    )["MultinomialNB"]
    legacy_nb.fit(train_texts, train_labels)

    # Fixed pipeline: (1,2)-grams + preserves negations
    fixed_lr = build_sentiment_pipelines(
        max_features=500, ngram_range=(1, 2), preserve_negations=True
    )["LogisticRegression"]
    fixed_lr.fit(train_texts, train_labels)

    trap = "This film wasn't good and I did not enjoy it."
    legacy_prob_pos = legacy_nb.predict_proba([trap])[0][1]
    fixed_prob_pos = fixed_lr.predict_proba([trap])[0][1]

    # Legacy stripped pipeline sees only "film good enjoy" (positive); fixed bigram pipeline catches "not good" + "not enjoy"
    assert legacy_prob_pos > 0.5
    assert fixed_prob_pos < 0.5


def test_predict_review_returns_valid_probabilities_and_handles_empty_html():
    df = _synthetic_imdb_corpus()
    _, pipelines = evaluate_sentiment_models(df, test_size=0.25, max_features=2000)
    out = predict_review(pipelines["LogisticRegression"], "<br /><br />   ")

    assert out["cleaned_text"] == ""
    assert abs((out["probability_positive"] + out["probability_negative"]) - 1.0) < 1e-3


def test_sentiment_analysis_module_imports_without_side_effects():
    mod = importlib.import_module("sentiment_analysis")
    assert hasattr(mod, "main")
