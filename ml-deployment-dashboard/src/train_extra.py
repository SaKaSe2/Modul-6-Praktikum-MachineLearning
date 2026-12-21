from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_wine(as_frame=True)
    df = dataset.frame.copy()
    df.to_csv(DATA_DIR / "extra_dataset.csv", index=False)

    feature_names = list(dataset.feature_names)
    target_names = [f"Cultivar {i + 1} ({name})" for i, name in enumerate(dataset.target_names)]

    X = df[feature_names]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    print(f"Dataset shape: {df.shape}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    feature_stats = {}
    for col in feature_names:
        feature_stats[col] = {
            "min": round(float(df[col].min()), 3),
            "max": round(float(df[col].max()), 3),
            "mean": round(float(df[col].mean()), 3),
        }

    samples = {}
    for idx, label in enumerate(target_names):
        row = df[df["target"] == idx].iloc[0]
        samples[label] = {col: round(float(row[col]), 4) for col in feature_names}

    artifact = {
        "pipeline": pipeline,
        "feature_names": feature_names,
        "target_names": target_names,
        "feature_stats": feature_stats,
        "samples": samples,
        "test_accuracy": float(test_acc),
        "n_samples": int(len(df)),
    }

    out_path = MODEL_DIR / "extra_model_flask.pkl"
    joblib.dump(artifact, out_path)
    print(f"Extra model saved to: {out_path}")


if __name__ == "__main__":
    main()
