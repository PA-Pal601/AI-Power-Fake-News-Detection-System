"""
Fake News Detection - Flask API
---------------------------------
Serves the trained TF-IDF + PassiveAggressiveClassifier model behind a
REST API, and also serves the static frontend (frontend/index.html).

Endpoints:
    GET  /api/health        -> service + model status
    GET  /api/metrics        -> training metrics (accuracy, confusion matrix, etc.)
    POST /api/predict        -> { "text": "..." }  -> prediction + confidence + top words

Run:  python app.py
Then open http://localhost:5001 in your browser.
"""

import os
import re
import json
import string

import joblib # pyright: ignore[reportMissingImports]
import numpy as np # pyright: ignore[reportMissingImports]
from flask import Flask, request, jsonify, send_from_directory # type: ignore
from flask_cors import CORS # type: ignore

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app)

# ---------------------------------------------------------------------------
# Load model artifacts once at startup
# ---------------------------------------------------------------------------
model = None
vectorizer = None
metrics = {}
feature_names = None

def load_artifacts():
    global model, vectorizer, metrics, feature_names
    model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
    vectorizer = joblib.load(os.path.join(MODEL_DIR, "vectorizer.pkl"))
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
    feature_names = np.array(vectorizer.get_feature_names_out())

load_artifacts()


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def top_contributing_words(x_vec, coef, top_n=8):
    """Return the words in the input that pushed the decision most
    toward FAKE and most toward REAL, using the linear model's coefficients."""
    row = x_vec.tocoo()
    contributions = []
    for col, val in zip(row.col, row.data):
        weight = coef[col]
        contributions.append((feature_names[col], float(val * weight))) # pyright: ignore[reportOptionalSubscript]

    contributions.sort(key=lambda t: t[1])
    toward_real = [w for w, c in contributions if c < 0][:top_n]
    toward_fake = [w for w, c in contributions[::-1] if c > 0][:top_n]
    return toward_fake, toward_real


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "model_name": metrics.get("model_name", "unknown"),
    })


@app.route("/api/metrics")
def get_metrics():
    return jsonify(metrics)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "Please provide non-empty 'text'."}), 400

    if len(text.split()) < 4:
        return jsonify({"error": "Please provide more text (at least a few words) for a reliable prediction."}), 400

    cleaned = clean_text(text)
    x_vec = vectorizer.transform([cleaned]) # pyright: ignore[reportOptionalMemberAccess]

    pred = int(model.predict(x_vec)[0])          # pyright: ignore[reportOptionalMemberAccess] # 0 = REAL, 1 = FAKE
    label = "FAKE" if pred == 1 else "REAL"

    # PassiveAggressiveClassifier has decision_function, not predict_proba.
    # Convert the signed distance-from-hyperplane into a pseudo-confidence via sigmoid.
    if hasattr(model, "decision_function"):
        raw_score = float(model.decision_function(x_vec)[0]) # pyright: ignore[reportOptionalMemberAccess]
        confidence = float(sigmoid(abs(raw_score)))
    elif hasattr(model, "predict_proba"):
        proba = model.predict_proba(x_vec)[0] # pyright: ignore[reportOptionalMemberAccess]
        raw_score = float(proba[1] - proba[0])
        confidence = float(max(proba))
    else:
        raw_score = 0.0
        confidence = 0.5

    top_fake_words, top_real_words = [], []
    coef = None
    if hasattr(model, "coef_"):
        coef = model.coef_[0] # type: ignore
        top_fake_words, top_real_words = top_contributing_words(x_vec, coef)

    return jsonify({
        "label": label,
        "confidence": round(confidence * 100, 2),
        "raw_score": round(raw_score, 4),
        "signals": {
            "words_suggesting_fake": top_fake_words,
            "words_suggesting_real": top_real_words,
        },
        "model_name": metrics.get("model_name", "unknown"),
        "disclaimer": "This is an automated ML prediction based on writing-style patterns learned from a training dataset. It is a decision-support tool, not a fact-checker \u2014 always verify important claims against trusted, primary sources.",
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
