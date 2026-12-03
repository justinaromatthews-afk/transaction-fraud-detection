"""Flask server: serves the web page and the prediction API."""
from pathlib import Path

from flask import Flask, jsonify, request

from .predictor import MODEL_PATH, Predictor, validate

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def create_app(predictor=None) -> Flask:
    app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")

    if predictor is None and MODEL_PATH.exists():
        predictor = Predictor()

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", model_loaded=predictor is not None)

    @app.post("/api/predict")
    def predict():
        if predictor is None:
            return jsonify(error="Model not found. Run 'python train.py' or copy "
                                 "fraud_detection_xgboost.pkl into the model folder, "
                                 "then restart the server."), 503
        try:
            transaction = validate(request.get_json(silent=True))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(predictor.predict(transaction))

    return app
