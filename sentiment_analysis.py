"""CLI trainer and interactive review predictor for the IMDB 50K sentiment pipeline."""

from __future__ import annotations

import os
import joblib
import pandas as pd

from sentiment_pipeline import evaluate_sentiment_models, predict_review


def main(csv_path: str = "IMDB_Dataset.csv") -> None:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Could not find '{csv_path}'. Download IMDB_Dataset.csv from Kaggle and place it in the repo root."
        )

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df):,} rows from {csv_path}.")
    metrics, pipelines = evaluate_sentiment_models(df)

    for model_name, scores in metrics.items():
        print(
            f"{model_name:18s} | Accuracy: {scores['accuracy']:.4f} | "
            f"F1: {scores['f1']:.4f} | ROC-AUC: {scores['roc_auc']:.4f}"
        )

    best_name = max(metrics, key=lambda k: metrics[k]["f1"])
    best_pipe = pipelines[best_name]
    joblib.dump(best_pipe, "sentiment_pipeline.pkl")
    print(f"Saved best fold-isolated pipeline ({best_name}) to sentiment_pipeline.pkl.")

    print("\nTry your own movie review:")
    sample = input("Enter a movie review: ").strip()
    if sample:
        result = predict_review(best_pipe, sample)
        conf = max(result["probability_positive"], result["probability_negative"]) * 100.0
        print(f"Predicted Sentiment: {result['label']} ({conf:.1f}% confidence)")


if __name__ == "__main__":
    main()
