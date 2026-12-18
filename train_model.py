"""
Fake News Detection - Model Training Script
----------------------------------------------
Trains a text-classification pipeline (TF-IDF + PassiveAggressiveClassifier)
on the fake_or_real_news dataset and saves the trained model + vectorizer
to disk for use by the Flask API (app.py).

Run:  python train_model.py
"""

import re
import string
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

DATA_PATH = "../data/fake_or_real_news.csv"
MODEL_DIR = "../model"


def clean_text(text: str) -> str:
    """Basic text cleaning: lowercase, strip URLs/punctuation/digits/extra whitespace."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # remove URLs
    text = re.sub(r"\S+@\S+", " ", text)                  # remove emails
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)                      # remove digits
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    # IMPORTANT: train on "title + a short snippet of the body" rather than the
    # full article. Real users of the web form paste a headline or a short
    # paragraph (10-60 words), not an 800-word article. A model trained on
    # full articles learns "long, formally-structured article = REAL" and then
    # mislabels almost every short input as FAKE, regardless of its content.
    # Truncating the body to the first ~40 words keeps the model's training
    # distribution close to what it will actually see in production.
    SNIPPET_WORDS = 40

    def build_content(row):
        title = clean_text(row["title"])
        snippet = clean_text(" ".join(str(row["text"]).split()[:SNIPPET_WORDS]))
        return f"{title} {snippet}".strip()

    df["content"] = df.apply(build_content, axis=1)

    # Encode labels: FAKE -> 1, REAL -> 0  (1 = fake, matches intuitive "positive = alert")
    df["target"] = df["label"].map({"FAKE": 1, "REAL": 0})

    X = df["content"]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Vectorizing text (TF-IDF)...")
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_df=0.7,
        min_df=3,
        ngram_range=(1, 2),
        max_features=60000,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Try a couple of models and keep the best one (simple bake-off, good for a project report)
    candidates = {
        "PassiveAggressiveClassifier": PassiveAggressiveClassifier(max_iter=100, random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=1000, C=5, random_state=42),
        "MultinomialNB": MultinomialNB(),
    }

    results = {}
    trained = {}

    for name, clf in candidates.items():
        clf.fit(X_train_tfidf, y_train)
        preds = clf.predict(X_test_tfidf)
        acc = accuracy_score(y_test, preds)
        results[name] = acc
        trained[name] = clf
        print(f"\n{name}: accuracy = {acc:.4f}")
        print(classification_report(y_test, preds, target_names=["REAL", "FAKE"]))

    # Prefer Logistic Regression: it exposes predict_proba (a properly
    # calibrated confidence score), which the API needs for the confidence
    # bar shown in the UI. PassiveAggressive only gives a raw, uncalibrated
    # decision-function distance, which tends to look overconfident/skewed.
    best_name = "LogisticRegression" if "LogisticRegression" in trained else max(results, key=results.get)
    best_model = trained[best_name]
    best_acc = results[best_name]

    print("\n================================")
    print("Model comparison (test accuracy):")
    for name, acc in sorted(results.items(), key=lambda x: -x[1]):
        print(f"  {name:30s} {acc:.4f}")
    print(f"\nBest model: {best_name} ({best_acc:.4f}) -> saving this one.")
    print("================================\n")

    cm = confusion_matrix(y_test, best_model.predict(X_test_tfidf))
    print("Confusion matrix (rows=actual, cols=predicted) [REAL, FAKE]:")
    print(cm)

    # 5-fold cross validation on the chosen model for a more robust estimate
    cv_scores = cross_val_score(best_model, X_train_tfidf, y_train, cv=5)
    print(f"\n5-fold CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # Save artifacts
    import os
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, f"{MODEL_DIR}/model.pkl")
    joblib.dump(vectorizer, f"{MODEL_DIR}/vectorizer.pkl")

    meta = {
        "model_name": best_name,
        "test_accuracy": float(best_acc),
        "cv_mean_accuracy": float(cv_scores.mean()),
        "cv_std_accuracy": float(cv_scores.std()),
        "confusion_matrix": cm.tolist(),
        "labels": {"0": "REAL", "1": "FAKE"},
        "n_train_samples": int(X_train.shape[0]),
        "n_test_samples": int(X_test.shape[0]),
    }
    import json
    with open(f"{MODEL_DIR}/metrics.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved model, vectorizer, and metrics to '{MODEL_DIR}/'")


if __name__ == "__main__":
    main()
