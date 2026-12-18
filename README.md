<<<<<<< HEAD
# AI-Power-Fake-News-Detection-System
=======
# TRUTH DESK — AI-Based Fake News Detection (Final Year Project)

A full-stack fake news detection system: a machine-learning classifier trained on
real-world labeled news data, served through a Flask REST API, with a polished
web interface where a user pastes a headline/article and instantly gets a
verdict (REAL / FAKE), a confidence score, and the specific words that drove
the decision.

---

## 1. Project Structure

```
fake-news-detector/
├── backend/
│   ├── app.py              # Flask API (serves predictions + the frontend)
│   ├── train_model.py       # Training script (run once to build the model)
│   └── requirements.txt     # Python dependencies
├── data/
│   └── fake_or_real_news.csv   # Labeled dataset (6,335 articles, REAL/FAKE)
├── model/                   # Generated after training
│   ├── model.pkl             # Trained classifier
│   ├── vectorizer.pkl        # Fitted TF-IDF vectorizer
│   └── metrics.json          # Accuracy, confusion matrix, etc.
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
└── README.md
```

## 2. How It Works (Architecture)

```
 [ Browser ]
     │  paste article text, click "Run Analysis"
     ▼
 [ frontend/script.js ]  --- POST /api/predict ---▶  [ Flask app.py ]
     ▲                                                     │
     │  JSON: {label, confidence, flagged words}           │ 1. clean_text()
     └─────────────────────────────────────────────────────┤ 2. TF-IDF vectorize
                                                            │ 3. classifier.predict()
                                                            ▼
                                                    model.pkl + vectorizer.pkl
                                                    (trained offline by train_model.py)
```

- **Data layer**: `data/fake_or_real_news.csv` — 6,335 news articles labeled
  REAL or FAKE (title + full text), a well-known benchmark dataset for this task.
- **ML layer**: `train_model.py` cleans the text, converts it to TF-IDF
  features (unigrams + bigrams), and trains/compares three classifiers
  (Passive-Aggressive, Logistic Regression, Multinomial Naive Bayes),
  automatically keeping the best-performing one.
- **API layer**: `app.py` loads the saved model once at startup and exposes
  `/api/predict`, `/api/metrics`, and `/api/health`.
- **Web layer**: a static HTML/CSS/JS frontend (no build step needed) that
  calls the API and renders the verdict, a confidence bar, and the specific
  words that pushed the model toward FAKE or REAL — this makes the "black
  box" model explainable, which is important to call out in your project
  report/viva.

## 3. Model Performance (on held-out test data)

| Metric | Value |
|---|---|
| Model selected | Passive-Aggressive Classifier (TF-IDF features) |
| Test accuracy | **94.2%** |
| 5-fold cross-validation accuracy | 93.9% (± 0.13%) |
| Training articles | 5,068 |
| Test articles | 1,267 |

The training script also reports Logistic Regression (93.2%) and Multinomial
Naive Bayes (90.2%) for comparison — useful if your report requires a model
comparison section.

## 4. Setup & Running Locally

### Prerequisites
- Python 3.9+
- pip

### Step 1 — Install dependencies
```bash
cd backend
pip install -r requirements.txt
```

### Step 2 — Train the model (creates the `model/` folder)
```bash
python train_model.py
```
This reads `data/fake_or_real_news.csv`, trains the classifiers, prints
accuracy/precision/recall/confusion-matrix for each, and saves the best
model to `model/model.pkl` and `model/vectorizer.pkl`.

### Step 3 — Run the web app
```bash
python app.py
```
Then open **http://localhost:5000** in your browser. The Flask server serves
both the API and the frontend, so there's nothing else to start.

## 5. API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Returns whether the model loaded successfully |
| GET | `/api/metrics` | Returns training accuracy, CV score, confusion matrix |
| POST | `/api/predict` | Body: `{"text": "..."}` → returns label, confidence, flagged words |

Example:
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Scientists confirm coffee cures the common cold overnight"}'
```

## 6. Ideas for Extending This Project (good for "Future Scope" section)

- Swap TF-IDF + linear model for a fine-tuned transformer (e.g. DistilBERT)
  for higher accuracy on nuanced/short text.
- Add a browser extension that scans a webpage or a URL-input mode that
  fetches and analyzes a live news article.
- Add source-credibility signals (domain reputation, publish date, author
  history) alongside the text-only signal.
- Add user feedback ("Was this correct?") to collect data for retraining.
- Deploy the Flask API with Gunicorn + a reverse proxy (Nginx) and host the
  frontend separately for a production-style deployment.

## 7. Important Note on Limitations (recommended to include in your report)

This system predicts **writing-style patterns** correlated with fake vs.
real news in its training data — it does not verify facts against real-world
truth. It should be presented as a decision-support/triage tool, not an
authoritative fact-checker. This is worth stating explicitly in your project
report's limitations/ethics section.

## 8. Dataset Credit

Dataset: `fake_or_real_news.csv`, a well-known benchmark used in the original
"Fake News" project by G. McIntire, further hosted by L. Hamel
(github.com/lutzhamel/fake-news). Cite this source in your report's
references section.
>>>>>>> 7fd3a32 (Initial project upload)
