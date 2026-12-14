"""
Train Cloud ML Models for VitalGuard-AI:
  1. Cloud NLP Zone Classifier (TF-IDF + Calibrated LogisticRegression) -> cloud_nlp_pipeline.pkl
  2. Spatial + Context Risk ML (RandomForestClassifier) -> risk_rf_model.pkl

Features for Risk ML:
  [dist_to_safety_m, dist_to_red_m, matched_zone_id, hour_of_day,
   is_night, speed_kmh, dwell_time_sec, gsr_zscore]
  Output classes: 0 = SAFE, 1 = CAUTION, 2 = UNSAFE
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RANCHI_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "RanchiZoneDataset"))
NLP_CSV = os.path.join(RANCHI_DIR, "zone_nlp_train.csv")

NLP_MODEL_OUT = os.path.join(SCRIPT_DIR, "cloud_nlp_pipeline.pkl")
RISK_MODEL_OUT = os.path.join(SCRIPT_DIR, "risk_rf_model.pkl")

RANDOM_STATE = 42


def train_nlp_model():
    print("=" * 60)
    print("1. TRAINING CLOUD NLP ZONE CLASSIFIER")
    print("=" * 60)

    df = pd.read_csv(NLP_CSV).dropna()
    X = df["description"].astype(str).tolist()
    y = df["label"].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, max_features=1000)),
        ("clf", CalibratedClassifierCV(LogisticRegression(max_iter=1000, C=2.0), cv=3)),
    ])
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    print(classification_report(y_test, preds, target_names=["Green(0)", "Yellow(1)", "Red(2)"], zero_division=0))

    joblib.dump(pipeline, NLP_MODEL_OUT)
    print(f"Saved Cloud NLP pipeline: {NLP_MODEL_OUT}\n")


def generate_risk_dataset(n_samples=3000):
    """
    Generate realistic spatio-temporal + physiological feature vectors
    modeling safe, caution, and unsafe scenarios across Ranchi.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    labels = []

    for _ in range(n_samples):
        scenario = rng.choice(["safe_zone", "caution_zone", "red_zone", "outside_context"], p=[0.30, 0.25, 0.25, 0.20])
        hour = int(rng.integers(0, 24))
        is_night = 1 if (hour >= 21 or hour <= 5) else 0

        if scenario == "safe_zone":
            dist_safety = float(rng.uniform(0, 600))
            dist_red = float(rng.uniform(800, 6000))
            matched_zone = 0  # Green
            speed = float(rng.uniform(0.0, 12.0))
            dwell = float(rng.uniform(0, 1800))
            gsr_z = float(rng.normal(0.0, 0.8))
            label = 0 if (gsr_z < 2.2) else 1

        elif scenario == "caution_zone":
            dist_safety = float(rng.uniform(400, 2500))
            dist_red = float(rng.uniform(400, 3000))
            matched_zone = 1  # Yellow
            speed = float(rng.uniform(0.0, 18.0))
            dwell = float(rng.uniform(0, 900))
            gsr_z = float(rng.normal(0.3, 1.0))
            # Yellow zone late at night with high dwell or stress becomes UNSAFE
            if is_night and (dwell > 300 or gsr_z > 1.5):
                label = 2
            else:
                label = 1

        elif scenario == "red_zone":
            dist_safety = float(rng.uniform(1200, 10000))
            dist_red = float(rng.uniform(0, 350))
            matched_zone = 2  # Red
            speed = float(rng.uniform(0.0, 45.0))
            dwell = float(rng.uniform(10, 1200))
            gsr_z = float(rng.normal(1.2, 1.1))
            label = 2

        else:  # Outside any predefined circle (-1)
            dist_safety = float(rng.uniform(100, 8000))
            dist_red = float(rng.uniform(100, 5000))
            matched_zone = -1
            speed = float(rng.uniform(0.0, 55.0))
            dwell = float(rng.uniform(0, 900))
            gsr_z = float(rng.normal(0.2, 1.1))

            if dist_red < 500 and (is_night or gsr_z > 1.2):
                label = 2
            elif dist_safety > 3500 and is_night:
                label = 2
            elif speed > 45.0 and is_night:
                label = 1
            elif dist_safety <= 1200 and not is_night:
                label = 0
            else:
                label = 1 if (is_night or dist_safety > 2000) else 0

        rows.append([dist_safety, dist_red, matched_zone, hour, is_night, speed, dwell, gsr_z])
        labels.append(label)

    return np.asarray(rows, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def train_risk_model():
    print("=" * 60)
    print("2. TRAINING SPATIAL + CONTEXT RISK ML (RandomForest)")
    print("=" * 60)

    X, y = generate_risk_dataset(3600)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    preds = rf.predict(X_test)
    print(classification_report(y_test, preds, target_names=["SAFE(0)", "CAUTION(1)", "UNSAFE(2)"], zero_division=0))

    joblib.dump(rf, RISK_MODEL_OUT)
    print(f"Saved Risk ML model: {RISK_MODEL_OUT}\n")


if __name__ == "__main__":
    train_nlp_model()
    train_risk_model()
