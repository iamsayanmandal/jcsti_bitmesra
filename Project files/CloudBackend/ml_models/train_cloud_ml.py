"""
Train Cloud ML Models for VitalGuard-AI:
  1. Cloud NLP Zone Classifier (TF-IDF + Calibrated LogisticRegression) -> cloud_nlp_pipeline.pkl
  2. 12-Feature Context + Schedule Risk ML (RandomForestClassifier) -> risk_rf_model.pkl

Features for Risk ML (12 realistic features):
  [dist_to_safety_m, dist_to_red_m, matched_zone_id, crowd_score, traffic_level,
   lighting_score, cctv_available, hour_of_day, is_night, time_area_mismatch,
   schedule_mismatch, dist_from_scheduled_m]
Output classes: 0 = SAFE, 1 = CAUTION, 2 = UNSAFE
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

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


def generate_risk_dataset(n_samples=4500):
    rng = np.random.default_rng(RANDOM_STATE)
    rows, labels = [], []

    for _ in range(n_samples):
        scenario = rng.choice(
            ["safe_hub", "park", "residential", "red_zone", "outside"],
            p=[0.28, 0.18, 0.18, 0.20, 0.16],
        )
        hour = int(rng.integers(0, 24))
        is_night = 1 if (hour >= 20 or hour <= 5) else 0
        schedule_mismatch = int(rng.choice([0, 1], p=[0.80, 0.20]))
        dist_sched = float(rng.uniform(350, 4000)) if schedule_mismatch else float(rng.uniform(0, 200))

        if scenario == "safe_hub":
            dist_safety = float(rng.uniform(0, 500))
            dist_red = float(rng.uniform(900, 6000))
            matched = 0
            crowd = float(rng.uniform(0.65, 0.95) if not is_night else rng.uniform(0.25, 0.70))
            traffic = int(rng.choice([1, 2]))
            lighting = float(rng.uniform(0.75, 0.98))
            cctv = 1
            time_mismatch = 1 if (hour >= 22 or hour <= 4) and crowd < 0.35 else 0
            label = 1 if (schedule_mismatch or time_mismatch) else 0

        elif scenario == "park":
            dist_safety = float(rng.uniform(300, 3500))
            dist_red = float(rng.uniform(600, 4000))
            matched = 1
            crowd = float(rng.uniform(0.60, 0.85) if not is_night else rng.uniform(0.02, 0.15))
            traffic = 0
            lighting = float(rng.uniform(0.20, 0.45))
            cctv = 0
            time_mismatch = 1 if is_night else 0
            # Park at night is UNSAFE!
            if is_night:
                label = 2
            elif schedule_mismatch:
                label = 1
            else:
                label = 1 if lighting < 0.30 else 0

        elif scenario == "residential":
            dist_safety = float(rng.uniform(400, 3000))
            dist_red = float(rng.uniform(500, 3500))
            matched = 1
            crowd = float(rng.uniform(0.45, 0.65) if not is_night else rng.uniform(0.15, 0.35))
            traffic = 1
            lighting = float(rng.uniform(0.50, 0.75))
            cctv = 0
            time_mismatch = 0
            if schedule_mismatch and is_night:
                label = 2
            elif schedule_mismatch or is_night:
                label = 1
            else:
                label = 0

        elif scenario == "red_zone":
            dist_safety = float(rng.uniform(1200, 9000))
            dist_red = float(rng.uniform(0, 350))
            matched = 2
            crowd = float(rng.uniform(0.02, 0.45))
            traffic = int(rng.choice([0, 2]))
            lighting = float(rng.uniform(0.05, 0.30))
            cctv = 0
            time_mismatch = 1 if is_night else 0
            label = 2

        else:  # Outside any predefined circle
            dist_safety = float(rng.uniform(200, 8000))
            dist_red = float(rng.uniform(200, 5000))
            matched = -1
            crowd = float(rng.uniform(0.10, 0.60) if not is_night else rng.uniform(0.05, 0.25))
            traffic = int(rng.choice([0, 1, 2]))
            lighting = float(rng.uniform(0.15, 0.70))
            cctv = 0
            time_mismatch = 1 if (is_night and crowd < 0.20) else 0

            if (dist_red < 500 and is_night) or (schedule_mismatch and dist_sched > 1200) or (dist_safety > 3500 and is_night):
                label = 2
            elif is_night or schedule_mismatch or dist_safety > 2000:
                label = 1
            else:
                label = 0

        rows.append([
            dist_safety, dist_red, matched, crowd, traffic,
            lighting, cctv, hour, is_night, time_mismatch,
            schedule_mismatch, dist_sched,
        ])
        labels.append(label)

    return np.asarray(rows, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def train_risk_model():
    print("=" * 60)
    print("2. TRAINING 12-FEATURE CONTEXT + SCHEDULE RISK ML")
    print("=" * 60)

    X, y = generate_risk_dataset(4500)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=180,
        max_depth=14,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    preds = rf.predict(X_test)
    print(classification_report(y_test, preds, target_names=["SAFE(0)", "CAUTION(1)", "UNSAFE(2)"], zero_division=0))

    joblib.dump(rf, RISK_MODEL_OUT)
    print(f"Saved 12-feature Risk ML model: {RISK_MODEL_OUT}\n")


if __name__ == "__main__":
    train_nlp_model()
    train_risk_model()
