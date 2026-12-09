# Text Sentiment Analysis (IMDB 50K Negation & TF-IDF Lab)

**Live Interactive Lab:** [ahsankhizar5.github.io/text-sentiment-analysis](https://ahsankhizar5.github.io/text-sentiment-analysis/)

![Review Polarity Lab Preview](docs/sentiment-hero.png)

I originally built an 81-line IMDB movie review classifier using NLTK, TF-IDF, and Naive Bayes that scored **85.13% accuracy** (`85%` F1) on Kaggle's 50,000-review dataset. When I came back to audit the repo, I didn't expect four textbook NLP mistakes hiding inside those 81 lines and the old README.

I didn't want to hide them. I've rebuilt the workflow cleanly in `sentiment_pipeline.py`, cleaned up `sentiment_analysis.py` so importing it won't crash on missing CSV files, checked in the missing `requirements.txt`, written 6 offline `pytest` checks, and built the browser debugger above so you can test negation traps yourself.

## Four Real NLP Bugs I Found and Fixed

1. **NLTK Stopword Removal Erased Negations**
   NLTK's English stopword list includes `not`, `no`, `nor`, `never`, and `wasn't`. Stripping apostrophes before tokenizing and dropping stopwords turned `"wasn't good, did not enjoy"` into `"good enjoy"`, which flipped negative reviews positive. Now `clean_review_text()` expands negative contractions (`wasn't` to `was not`) and keeps every negation word intact for `(1, 2)`-gram TF-IDF.
2. **Pre-Split TF-IDF Data Leakage**
   My original script ran `vectorizer.fit_transform(df['clean_review'])` across all 50,000 rows before calling `train_test_split()`. That leaked test vocabulary rankings and IDF weights into training, and it didn't stratify the split either. Now `evaluate_sentiment_models()` splits with `stratify=y` first and fits `TfidfVectorizer` strictly inside an `sklearn.pipeline.Pipeline`.
3. **README vs Classifier Mismatch & Missing `requirements.txt`**
   My old README promised Logistic Regression and told readers to run `pip install -r requirements.txt`, even though `sentiment_analysis.py` actually trained `MultinomialNB()` and no `requirements.txt` existed. I've put both `MultinomialNB` and `LogisticRegression` side by side inside `build_sentiment_pipelines()`, and I've checked in `requirements.txt`.
4. **HTML `<br />` Word Fusion & Module Import Crashes**
   Replacing `<br /><br />` with an empty string glued neighboring words together (`"cinematography.<br />However"` became `"cinematographyhowever"`), and top-level `nltk.download()` plus `pd.read_csv()` ran whenever anyone imported the file. Now HTML tags become spaces and CLI training stays strictly inside `if __name__ == "__main__":`.

## Baseline vs Refactored Pipeline

| Dimension | Original `sentiment_analysis.py` | Refactored `sentiment_pipeline.py` |
| :--- | :--- | :--- |
| **Models** | `MultinomialNB` (`85.13%` accuracy, `85%` F1) | Both `MultinomialNB` and `LogisticRegression` |
| **Negation Handling** | Dropped by NLTK stopwords | Preserved + contraction expansion (`wasn't` to `was not`) |
| **N-Gram Range** | Unigrams `(1, 1)` | Bigrams `(1, 2)` with `sublinear_tf=True` |
| **TF-IDF Fitting** | Pre-split across full dataset (leaked) | Fold-isolated inside `sklearn.pipeline.Pipeline` |
| **HTML Cleaning** | Replaced with `""` (fuses words) | Replaced with `" "` (clean token boundaries) |
| **Offline Verification** | Required 66 MB CSV + NLTK download | `6` fast offline `pytest` checks |

## Run Offline Tests Locally

You don't need to download `IMDB_Dataset.csv` or run `nltk.download()` just to verify HTML spacing, negation bigrams, and zero-leakage fitting:

```bash
git clone https://github.com/ahsankhizar5/text-sentiment-analysis.git
cd text-sentiment-analysis
pip install -r requirements.txt
pytest -v
```

If you'd like to train on the full 50,000-review dataset, download `IMDB_Dataset.csv` from [Kaggle IMDB 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews), place it in the project root, and run:

```bash
python sentiment_analysis.py
```

## Project Structure

```text
text-sentiment-analysis/
├── sentiment_pipeline.py           # Negation-safe cleaner, fold-isolated TF-IDF (1,2) pipelines, evaluator
├── sentiment_analysis.py           # Side-effect-free CLI trainer and live review predictor
├── tests/
│   └── test_sentiment_pipeline.py  # 6 offline pytest checks (HTML, negations, leakage, bigram lift)
├── docs/
│   ├── index.html                  # Live Review Polarity & Negation Token Debugger (GitHub Pages)
│   └── sentiment-hero.png          # Verified desktop preview screenshot
├── requirements.txt
└── README.md
```

## License & Author

MIT Licensed. Built by [Ahsan Khizar](https://ahsankhizar.me) ([LinkedIn](https://www.linkedin.com/in/ahsankhizar5/) · [GitHub](https://github.com/ahsankhizar5)).
