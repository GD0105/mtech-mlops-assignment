# src/predict_api.py
from flask import Flask, request, jsonify
import pandas as pd
from pathlib import Path
import joblib
import logging
from src.utils import log_request_db

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model" / "model.joblib"

# load model at startup
model = joblib.load(MODEL_PATH)
app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    """
    Expects JSON: {"data": [ {feature1: val, feature2: val, ...}, {...} ] }
    """
    payload = request.get_json(force=True)
    data = payload.get("data")
    if data is None:
        return jsonify({"error": "Request must contain 'data' key with a list of records."}), 400

    df = pd.DataFrame(data)
    try:
        preds = model.predict(df)
        resp = {"predictions": preds.tolist()}
    except Exception as e:
        logging.exception("Prediction failed")
        return jsonify({"error": str(e)}), 500

    # logging
    logging.info(f"request: {payload}")
    logging.info(f"response: {resp}")
    try:
        log_request_db(str(payload), str(resp))
    except Exception as e:
        logging.error(f"DB log failed: {e}")

    return jsonify(resp)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
