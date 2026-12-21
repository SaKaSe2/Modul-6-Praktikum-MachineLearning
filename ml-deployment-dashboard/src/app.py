from __future__ import annotations

import json
import os
import tempfile
import zipfile
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


def check_artifacts() -> dict[str, bool]:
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
        "extra_flask": (MODEL_DIR / "extra_model_flask.pkl").exists(),
    }


@st.cache_resource
def load_image_model():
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
        return model, class_names
    except (TypeError, ValueError):
        # fallback bila arsip .keras disimpan di versi Keras yang lebih baru dari lokal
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
        return model, class_names


@st.cache_resource
def load_text_model():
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
    return tokenizer, model, class_names


@st.cache_resource
def load_tabular_model():
    from pytorch_tabnet.tab_model import TabNetClassifier

    encoders = joblib.load(MODEL_DIR / "tabnet_encoders.pkl")
    scaler = joblib.load(MODEL_DIR / "tabnet_scaler.pkl")
    feature_cols = joblib.load(MODEL_DIR / "tabnet_features.pkl")

    clf = TabNetClassifier()
    clf.load_model(str(MODEL_DIR / "tabnet_model.zip"))
    return encoders, scaler, feature_cols, clf


def render_overview(status: dict[str, bool]) -> None:
    st.title("Dashboard Deployment Model Machine Learning")
    st.write(
        "Aplikasi web ini mengintegrasikan seluruh model Transfer Learning dari Modul 5 "
        "(Image Classification, Text Classification, dan Tabular Classification) dalam "
        "satu dashboard interaktif tanpa retraining."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("1. Image Classification")
        st.metric("Test Accuracy (Modul 5)", "100.00%")
        st.write("Arsitektur: MobileNetV2 (frozen)")
        st.write("Kelas: paper, rock, scissors")
        st.caption("Status artefak: Siap" if status["image"] else "Status artefak: Belum tersedia")

    with col2:
        st.subheader("2. Text Classification")
        st.metric("Test Accuracy (Modul 5)", "88.32%")
        st.write("Arsitektur: BERT (bert-base-uncased)")
        st.write("Kelas: negative, neutral, positive")
        st.caption("Status artefak: Siap" if status["text"] else "Status artefak: Belum tersedia")

    with col3:
        st.subheader("3. Tabular Classification")
        st.metric("Test Accuracy (Modul 5)", "81.27%")
        st.write("Arsitektur: TabNet + SMOTE")
        st.write("Kelas: <=50K, >50K")
        st.caption("Status artefak: Siap" if status["tabular"] else "Status artefak: Belum tersedia")

    st.divider()
    st.subheader("Extra Model (Flask Web App)")
    st.write(
        "Untuk memenuhi target nilai penuh, tersedia model tambahan klasifikasi Wine "
        "(RandomForestClassifier + StandardScaler) yang dijalankan terpisah dengan Flask."
    )
    st.code("pdm run flask-app", language="bash")

    if not all([status["image"], status["text"], status["tabular"]]):
        st.warning(
            "Sebagian file model Modul 5 belum ada di folder models/. Jalankan cell export "
            "pada MODULE_5_MACHINE_LEARNING_TRANSFER_LEARNING (1).ipynb di Colab, lalu ekstrak "
            "isi export_models.zip ke folder models/."
        )


def render_image_page(ready: bool) -> None:
    st.header("Image Classification (Rock - Paper - Scissors)")
    st.write("Model: MobileNetV2 Transfer Learning | Input: gambar RGB di-resize ke 224x224 piksel.")

    if not ready:
        st.error("File image_model.keras dan image_classes.json belum ada di folder models/.")
        return

    model, class_names = load_image_model()
    uploaded = st.file_uploader("Upload gambar tangan (PNG/JPG)", type=["png", "jpg", "jpeg"])

    if uploaded is None:
        st.info("Silakan upload gambar terlebih dahulu untuk melihat prediksi.")
        return

    img = Image.open(uploaded).convert("RGB")
    col_img, col_res = st.columns([1, 1])

    with col_img:
        st.image(img, caption="Gambar Input", use_container_width=True)

    img_resized = img.resize((224, 224))
    img_array = np.expand_dims(np.asarray(img_resized, dtype="float32"), axis=0)
    probs = model.predict(img_array, verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    with col_res:
        st.metric("Hasil Prediksi", class_names[pred_idx])
        st.metric("Confidence", f"{probs[pred_idx] * 100:.2f}%")

        prob_df = pd.DataFrame({"Kelas": class_names, "Probabilitas": probs}).set_index("Kelas")
        st.bar_chart(prob_df)


def render_text_page(ready: bool) -> None:
    st.header("Text Sentiment Classification (Product Review)")
    st.write("Model: BERT (bert-base-uncased) | Kelas: negative, neutral, positive.")

    if not ready:
        st.error("Folder bert_sentiment/ dan text_classes.json belum ada di folder models/.")
        return

    tokenizer, model, class_names = load_text_model()

    if "review_input" not in st.session_state:
        st.session_state["review_input"] = ""

    c1, c2, c3 = st.columns(3)
    if c1.button("Contoh Positif"):
        st.session_state["review_input"] = (
            "love this wireless mouse very comfortable and battery lasts for months"
        )
    if c2.button("Contoh Netral"):
        st.session_state["review_input"] = (
            "the mouse arrived on time works okay for basic work nothing special"
        )
    if c3.button("Contoh Negatif"):
        st.session_state["review_input"] = (
            "stopped working after two weeks total waste of money very disappointed"
        )

    review_text = st.text_area(
        "Masukkan teks ulasan produk (bahasa Inggris)",
        key="review_input",
        height=120,
        placeholder="Tulis ulasan produk di sini...",
    )

    if st.button("Prediksi Sentimen", type="primary"):
        cleaned = review_text.strip()
        if not cleaned:
            st.warning("Teks ulasan masih kosong.")
            return

        enc = tokenizer(
            cleaned,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=1).squeeze(0).numpy()

        pred_idx = int(np.argmax(probs))
        col_a, col_b = st.columns(2)
        col_a.metric("Prediksi Sentimen", class_names[pred_idx].upper())
        col_b.metric("Confidence", f"{probs[pred_idx] * 100:.2f}%")

        prob_df = pd.DataFrame({"Sentimen": class_names, "Probabilitas": probs}).set_index("Sentimen")
        st.bar_chart(prob_df)


def render_tabular_page(ready: bool) -> None:
    st.header("Tabular Classification (Adult Income)")
    st.write("Model: TabNet (Pre-trained + Fine-tuned dengan SMOTE) | Target: <=50K atau >50K.")

    if not ready:
        st.error(
            "File tabnet_model.zip, tabnet_encoders.pkl, tabnet_scaler.pkl, atau "
            "tabnet_features.pkl belum ada di folder models/."
        )
        return

    encoders, scaler, feature_cols, clf = load_tabular_model()
    tab_names = ["<=50K", ">50K"]

    presets = {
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

    selected_preset = st.selectbox("Pilih preset contoh data", list(presets.keys()))
    defaults = presets[selected_preset]

    with st.form("tabular_form"):
        cols = st.columns(3)
        user_input = {}
        for idx, col in enumerate(feature_cols):
            container = cols[idx % 3]
            if col in encoders:
                options = encoders[col].classes_.tolist()
                default_val = defaults.get(col, options[0])
                default_idx = options.index(default_val) if default_val in options else 0
                user_input[col] = container.selectbox(col, options, index=default_idx)
            else:
                default_val = int(defaults.get(col, 0))
                user_input[col] = container.number_input(col, value=default_val, step=1)

        submitted = st.form_submit_button("Prediksi Income", type="primary")

    if submitted:
        row_df = pd.DataFrame([user_input], columns=feature_cols)
        for col, encoder in encoders.items():
            row_df[col] = encoder.transform(row_df[col])

        X_scaled = scaler.transform(row_df.values)
        pred_idx = int(clf.predict(X_scaled)[0])
        probs = clf.predict_proba(X_scaled)[0]

        col_a, col_b = st.columns(2)
        col_a.metric("Prediksi Pendapatan", tab_names[pred_idx])
        col_b.metric("Confidence", f"{probs[pred_idx] * 100:.2f}%")

        prob_df = pd.DataFrame({"Kelas": tab_names, "Probabilitas": probs}).set_index("Kelas")
        st.bar_chart(prob_df)


def main() -> None:
    st.set_page_config(page_title="Dashboard Klasifikasi ML - Modul 6", layout="wide")

    status = check_artifacts()

    st.sidebar.title("Navigasi Dashboard")
    page = st.sidebar.radio(
        "Pilih Model",
        [
            "Ringkasan Model",
            "Image Classification (CNN)",
            "Text Classification (BERT)",
            "Tabular Classification (TabNet)",
        ],
    )

    st.sidebar.divider()
    st.sidebar.subheader("Status Artefak")
    for key, label in [
        ("image", "Image (MobileNetV2)"),
        ("text", "Text (BERT)"),
        ("tabular", "Tabular (TabNet)"),
        ("extra_flask", "Extra Model (Flask)"),
    ]:
        st.sidebar.write(f"- {label}: {'Siap' if status[key] else 'Belum ada'}")

    if page == "Ringkasan Model":
        render_overview(status)
    elif page == "Image Classification (CNN)":
        render_image_page(status["image"])
    elif page == "Text Classification (BERT)":
        render_text_page(status["text"])
    elif page == "Tabular Classification (TabNet)":
        render_tabular_page(status["tabular"])


if __name__ == "__main__":
    main()
