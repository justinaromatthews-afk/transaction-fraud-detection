# Transaction Fraud Detection

A small end-to-end web app that scores a money transaction for fraud with an XGBoost model.

- **Backend:** Python, Flask
- **Frontend:** HTML, CSS, JavaScript
- **Model:** XGBoost with engineered balance features

## Project structure

```
fraud-detection-app/
├── backend/            API, input checks, feature engineering
├── frontend/           Web page
├── model/              Trained model (fraud_detection_xgboost.pkl)
├── data/               Put the dataset here (not uploaded to GitHub)
├── notebooks/          Original analysis notebook
├── tests/              Basic tests
├── train.py            Train and save the model
└── run.py              Start the app
```

## Run locally

1. Create a virtual environment inside the project folder.

   Windows:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
   macOS / Linux:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the libraries.
   ```
   pip install -r requirements.txt
   ```

3. Get a model, using **one** of these:
   - Copy the `fraud_detection_xgboost.pkl` created by the notebook into `model/`.
   - Or copy `AIML Dataset.csv` into `data/` and run `python train.py`.

4. Start the app.
   ```
   python run.py
   ```
   Open http://127.0.0.1:5000

## Deploy

### Render, Railway, or similar PaaS

Set the build command to `pip install -r requirements.txt`. Set the start
command to `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120 wsgi:app`.
Upload or build `model/fraud_detection_xgboost.pkl` before deployment; the
service returns HTTP 503 until a model is available.

### Docker

```bash
docker build -t fraud-detection-app .
docker run --rm -p 8080:8080 fraud-detection-app
```

If loading a copied `.pkl` fails with a version error, run `python train.py` to rebuild it.
Only load `.pkl` files you created or trust, because loading one can run code.

## API

`POST /api/predict`

```json
{"type": "TRANSFER", "step": 100, "amount": 50000,
 "oldbalanceOrg": 50000, "newbalanceOrig": 0,
 "oldbalanceDest": 10000, "newbalanceDest": 60000}
```

Response fields: `fraud_probability` (0 to 1), `threshold`, `is_fraud`.

`GET /api/health` shows whether the model is loaded.

## Tests

```
python -m unittest discover tests
```

## Notebook results (test set)

| Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 1.0000 | 0.9927 | 0.9963 | 0.9999 | 0.9980 |

## Limitations

- The model uses balances recorded **after** the transaction, so it suits review of completed
  transactions, not blocking them beforehand.
- The very high scores may depend on balance patterns specific to this dataset and should not
  be assumed to hold on real banking data.
- The fraud score is not a calibrated probability, since training weights the fraud class heavily.
- This is a learning project that runs on a local development server.
