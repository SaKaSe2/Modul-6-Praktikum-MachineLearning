from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "extra_model_flask.pkl"

app = Flask(__name__, template_folder="templates")


def load_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model belum ditemukan di {MODEL_PATH}. Jalankan src/train_extra.py terlebih dahulu."
        )
    return joblib.load(MODEL_PATH)


ARTIFACT = load_artifact()


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        feature_names=ARTIFACT["feature_names"],
        target_names=ARTIFACT["target_names"],
        feature_stats=ARTIFACT["feature_stats"],
        samples=ARTIFACT["samples"],
        test_accuracy=round(ARTIFACT["test_accuracy"] * 100, 2),
        n_samples=ARTIFACT["n_samples"],
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    feature_names = ARTIFACT["feature_names"]
    target_names = ARTIFACT["target_names"]
    pipeline = ARTIFACT["pipeline"]

    try:
        values = {}
        for col in feature_names:
            if col not in payload:
                return jsonify({"error": f"Fitur '{col}' wajib diisi."}), 400
            values[col] = float(payload[col])
    except (TypeError, ValueError):
        return jsonify({"error": "Semua nilai fitur harus berupa angka yang valid."}), 400

    input_df = pd.DataFrame([values], columns=feature_names)
    pred_idx = int(pipeline.predict(input_df)[0])
    probs = pipeline.predict_proba(input_df)[0]

    prob_list = [
        {"label": label, "probability": round(float(prob) * 100, 2)}
        for label, prob in zip(target_names, probs)
    ]

    return jsonify(
        {
            "predicted_class": target_names[pred_idx],
            "confidence": round(float(probs[pred_idx]) * 100, 2),
            "probabilities": prob_list,
        }
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": MODEL_PATH.exists()})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
