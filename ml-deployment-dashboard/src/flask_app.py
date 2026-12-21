from __future__ import annotations

import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

app = Flask(__name__, template_folder="templates")
_MODEL_CACHE: dict[str, Any] = {}

TABULAR_CLASS_NAMES = ["<=50K", ">50K"]
TABULAR_PRESETS = {
    "Profil A (Potensi >50K)": {
        "age": 45,
        "workclass": "Private",
        "fnlwgt": 180000,
        "education": "Masters",
        "educational-num": 14,
        "marital-status": "Married-civ-spouse",
        "occupation": "Exec-managerial",
        "relationship": "Husband",
        "race": "White",
        "gender": "Male",
        "capital-gain": 7298,
        "capital-loss": 0,
        "hours-per-week": 50,
        "native-country": "United-States",
    },
    "Profil B (Potensi <=50K)": {
        "age": 21,
        "workclass": "Private",
        "fnlwgt": 210000,
        "education": "HS-grad",
        "educational-num": 9,
        "marital-status": "Never-married",
        "occupation": "Other-service",
        "relationship": "Own-child",
        "race": "White",
        "gender": "Female",
        "capital-gain": 0,
        "capital-loss": 0,
        "hours-per-week": 25,
        "native-country": "United-States",
    },
}

TEXT_PRESETS = {
    "Contoh Positif": "love this wireless mouse very comfortable and battery lasts for months",
    "Contoh Netral": "the mouse arrived on time works okay for basic work nothing special",
    "Contoh Negatif": "stopped working after two weeks total waste of money very disappointed",
}


def check_artifacts() -> dict[str, bool]:
    """Memeriksa ketersediaan file model dan preprocessing di folder models/."""
    bert_dir = MODEL_DIR / "bert_sentiment"
    bert_ready = bert_dir.exists() and (
        (bert_dir / "model.safetensors").exists()
        or (bert_dir / "pytorch_model.bin").exists()
        or (bert_dir / "tf_model.h5").exists()
    )
    return {
        "image": (MODEL_DIR / "image_model.keras").exists()
        and (MODEL_DIR / "image_classes.json").exists(),
        "text": bert_ready and (MODEL_DIR / "text_classes.json").exists(),
        "tabular": (MODEL_DIR / "tabnet_model.zip").exists()
        and (MODEL_DIR / "tabnet_encoders.pkl").exists()
        and (MODEL_DIR / "tabnet_scaler.pkl").exists()
        and (MODEL_DIR / "tabnet_features.pkl").exists(),
        "extra": (MODEL_DIR / "extra_model_flask.pkl").exists(),
    }


def build_prediction_response(class_names: list[str], probs: np.ndarray) -> dict[str, Any]:
    """Menyeragamkan format respons JSON hasil prediksi untuk semua endpoint."""
    pred_idx = int(np.argmax(probs))
    prob_list = [
        {"label": label, "probability": round(float(prob) * 100, 2)}
        for label, prob in zip(class_names, probs)
    ]
    return {
        "predicted_class": class_names[pred_idx],
        "confidence": round(float(probs[pred_idx]) * 100, 2),
        "probabilities": prob_list,
    }


def get_image_model():
    """Memuat model MobileNetV2 sekali ke cache memori."""
    if "image" in _MODEL_CACHE:
        return _MODEL_CACHE["image"]

    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    with open(MODEL_DIR / "image_classes.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)

    model_path = MODEL_DIR / "image_model.keras"
    try:
        model = keras.models.load_model(
            model_path,
            custom_objects={"preprocess_input": preprocess_input},
            safe_mode=False,
        )
    except (TypeError, ValueError):
        # Fallback saat versi Keras lokal berbeda dengan versi Colab tempat model diekspor
        img_size = (224, 224)
        data_augmentation = keras.Sequential(
            [
                layers.RandomFlip("horizontal"),
                layers.RandomRotation(0.1),
                layers.RandomZoom(0.15),
            ],
            name="augmentation",
        )
        base_model = MobileNetV2(weights=None, include_top=False, input_shape=img_size + (3,))
        base_model.trainable = False

        inputs = keras.Input(shape=img_size + (3,))
        x = data_augmentation(inputs)
        x = layers.Lambda(preprocess_input, output_shape=img_size + (3,), name="mobilenet_preprocess")(x)
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(len(class_names), activation="softmax")(x)
        model = keras.Model(inputs, outputs)

        with tempfile.TemporaryDirectory() as tmp_dir:
            weights_path = Path(tmp_dir) / "model.weights.h5"
            with zipfile.ZipFile(model_path, "r") as z:
                weights_path.write_bytes(z.read("model.weights.h5"))
            model.load_weights(weights_path)

    _MODEL_CACHE["image"] = (model, class_names)
    return _MODEL_CACHE["image"]


def get_text_model():
    """Memuat tokenizer dan model BERT sekali ke cache memori."""
    if "text" in _MODEL_CACHE:
        return _MODEL_CACHE["text"]

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    bert_dir = MODEL_DIR / "bert_sentiment"
    tokenizer = AutoTokenizer.from_pretrained(str(bert_dir))

    has_pt = (bert_dir / "model.safetensors").exists() or (bert_dir / "pytorch_model.bin").exists()
    if has_pt:
        model = AutoModelForSequenceClassification.from_pretrained(str(bert_dir))
    else:
        model = AutoModelForSequenceClassification.from_pretrained(str(bert_dir), from_tf=True)
    model.eval()

    with open(MODEL_DIR / "text_classes.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)

    _MODEL_CACHE["text"] = (tokenizer, model, class_names)
    return _MODEL_CACHE["text"]


def get_tabular_metadata() -> tuple[dict[str, Any], list[str]]:
    """Memuat encoder dan urutan fitur TabNet untuk merender form HTML."""
    if "tabular_meta" in _MODEL_CACHE:
        return _MODEL_CACHE["tabular_meta"]

    encoders = joblib.load(MODEL_DIR / "tabnet_encoders.pkl")
    feature_cols = joblib.load(MODEL_DIR / "tabnet_features.pkl")
    _MODEL_CACHE["tabular_meta"] = (encoders, feature_cols)
    return _MODEL_CACHE["tabular_meta"]


def get_tabular_model():
    """Memuat model TabNet dan scaler sekali ke cache memori."""
    if "tabular" in _MODEL_CACHE:
        return _MODEL_CACHE["tabular"]

    from pytorch_tabnet.tab_model import TabNetClassifier

    encoders, feature_cols = get_tabular_metadata()
    scaler = joblib.load(MODEL_DIR / "tabnet_scaler.pkl")

    clf = TabNetClassifier()
    clf.load_model(str(MODEL_DIR / "tabnet_model.zip"))

    _MODEL_CACHE["tabular"] = (encoders, scaler, feature_cols, clf)
    return _MODEL_CACHE["tabular"]


def get_extra_artifact() -> dict[str, Any]:
    """Memuat Pipeline Wine dan metadatanya sekali ke cache memori."""
    if "extra" in _MODEL_CACHE:
        return _MODEL_CACHE["extra"]

    model_path = MODEL_DIR / "extra_model_flask.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model belum ditemukan di {model_path}. Jalankan src/train_extra.py terlebih dahulu."
        )
    _MODEL_CACHE["extra"] = joblib.load(model_path)
    return _MODEL_CACHE["extra"]


@app.route("/", methods=["GET"])
def index():
    status = check_artifacts()
    extra = get_extra_artifact() if status["extra"] else None

    tabular_fields = []
    if status["tabular"]:
        encoders, feature_cols = get_tabular_metadata()
        for col in feature_cols:
            if col in encoders:
                tabular_fields.append(
                    {"name": col, "kind": "select", "options": encoders[col].classes_.tolist()}
                )
            else:
                tabular_fields.append({"name": col, "kind": "number", "options": []})

    return render_template(
        "index.html",
        status=status,
        text_presets=TEXT_PRESETS,
        tabular_fields=tabular_fields,
        tabular_presets=TABULAR_PRESETS,
        extra=extra,
    )


@app.route("/predict/image", methods=["POST"])
def predict_image():
    if not check_artifacts()["image"]:
        return jsonify({"error": "Artefak model citra belum lengkap di folder models/."}), 500

    file = request.files.get("image")
    if file is None or not file.filename:
        return jsonify({"error": "Silakan pilih file gambar (PNG/JPG) terlebih dahulu."}), 400

    try:
        img = Image.open(file.stream).convert("RGB").resize((224, 224))
    except Exception:
        return jsonify({"error": "File bukan gambar yang valid."}), 400

    model, class_names = get_image_model()
    img_array = np.expand_dims(np.asarray(img, dtype="float32"), axis=0)
    probs = model.predict(img_array, verbose=0)[0]
    return jsonify(build_prediction_response(class_names, probs))


@app.route("/predict/text", methods=["POST"])
def predict_text():
    if not check_artifacts()["text"]:
        return jsonify({"error": "Artefak model BERT belum lengkap di folder models/."}), 500

    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Teks ulasan masih kosong."}), 400

    import torch

    tokenizer, model, class_names = get_text_model()
    enc = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()

    return jsonify(build_prediction_response(class_names, probs))


@app.route("/predict/tabular", methods=["POST"])
def predict_tabular():
    if not check_artifacts()["tabular"]:
        return jsonify({"error": "Artefak model TabNet belum lengkap di folder models/."}), 500

    payload = request.get_json(silent=True) or {}
    encoders, scaler, feature_cols, clf = get_tabular_model()

    row: dict[str, Any] = {}
    for col in feature_cols:
        if col not in payload or payload[col] == "":
            return jsonify({"error": f"Kolom '{col}' wajib diisi."}), 400
        if col in encoders:
            val = str(payload[col])
            if val not in encoders[col].classes_:
                return jsonify({"error": f"Nilai '{val}' tidak valid untuk kolom '{col}'."}), 400
            row[col] = val
        else:
            try:
                row[col] = float(payload[col])
            except (TypeError, ValueError):
                return jsonify({"error": f"Kolom '{col}' harus berupa angka."}), 400

    row_df = pd.DataFrame([row], columns=feature_cols)
    for col, encoder in encoders.items():
        row_df[col] = encoder.transform(row_df[col])

    X_scaled = scaler.transform(row_df.values)
    probs = clf.predict_proba(X_scaled)[0]
    return jsonify(build_prediction_response(TABULAR_CLASS_NAMES, probs))


@app.route("/predict/extra", methods=["POST"])
@app.route("/predict", methods=["POST"])
def predict_extra():
    if not check_artifacts()["extra"]:
        return jsonify({"error": "Model extra Wine belum tersedia di folder models/."}), 500

    artifact = get_extra_artifact()
    payload = request.get_json(silent=True) or {}
    feature_names = artifact["feature_names"]
    target_names = artifact["target_names"]
    pipeline = artifact["pipeline"]

    values: dict[str, float] = {}
    try:
        for col in feature_names:
            if col not in payload:
                return jsonify({"error": f"Fitur '{col}' wajib diisi."}), 400
            values[col] = float(payload[col])
    except (TypeError, ValueError):
        return jsonify({"error": "Semua nilai fitur harus berupa angka yang valid."}), 400

    input_df = pd.DataFrame([values], columns=feature_names)
    probs = pipeline.predict_proba(input_df)[0]
    return jsonify(build_prediction_response(target_names, probs))


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "artifacts": check_artifacts()})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
