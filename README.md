# Crypto Reddit Sentiment Classifier

A lightweight sentiment classifier for crypto-related Reddit comments with a minimal FastAPI REST service.

## Results (this run)

- 5-fold CV (train only): **0.7416 ± 0.0301**
- Holdout accuracy (20% stratified): **0.7168**

## Approach
- **Model**: TF-IDF (word 1–2 grams, sublinear TF) + LinearSVC (C=1.0).
- **Rationale**: Strong performance on short texts, extremely fast CPU inference, minimal memory, and easy to deploy.
- **Scale & Cost**: This pipeline handles ≫10M predictions/day on a single small CPU VM, keeping infra costs under ~$100/mo (no GPUs).

## Quickstart

```bash

cd crypto-sentiment-classifier-updated

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

mkdir -p data
cp path/to/crypto_currency_sentiment_dataset.csv data/

python src/train.py

uvicorn api.main:app --host 0.0.0.0 --port 8000
# POST http://localhost:8000/predict  body: {"text": "Avax to the moon!"}
```

## Files
- `artifacts/model.joblib` – serialized sklearn Pipeline
- `api/main.py` – REST API (`/predict`, `/health`)
- `src/train.py` – training + CV + holdout evaluation
- `src/batch_predict.py` – pass your own multiple comments
- `plots/word_count_hist.png`, `plots/confusion_matrix.png` – EDA/Eval figures

## Notes
- Add more data and/or class weighting if future datasets become imbalanced.
- Consider emoji/exclamation features or a distilled transformer if you need nuance while keeping CPU costs low.



# ⚙️ How to Run

## 1️Local Setup (Recommended)
1. Create a virtual environment and install dependencies:

   python -m venv venv
   source venv/bin/activate   # On Linux/Mac
   venv\Scripts\activate      # On Windows

   pip install -r requirements.txt
 

2. Train (if needed) or use the pre-trained model:

   python scripts/train.py


   - Model artifacts (TF-IDF vectorizer + Linear SVM) will be saved under `artifacts/`.

3. Start the REST API:

   uvicorn api.main:app --host 0.0.0.0 --port 8000


4. Can trigger via API locally:

   curl -X POST "http://127.0.0.1:8000/predict"         -H "Content-Type: application/json"         -d '{"comment": "Bitcoin is going to the moon!"}'
   ```
   Response:
   ```json
   {"sentiment": "Positive"}
   ```

---

## Run with Docker (Optional) just i am providing because it can be additional things 
1. Build the Docker image:

   docker build -t crypto-sentiment .
 

2. Run the container:

   docker run -p 8000:8000 crypto-sentiment
 

3. Access API at:

   http://localhost:8000/docs


---

## Project Structure

crypto-sentiment-classifier/
│── api/                  # FastAPI app
│   └── main.py
│── artifacts/            # Saved model + vectorizer
│── data/                 # Dataset (CSV)
│── scripts/              # Training & evaluation scripts
│── requirements.txt
│── Dockerfile            # Optional containerization
│── README.md             # Documentation
