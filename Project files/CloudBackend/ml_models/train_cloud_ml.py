"""
Train & Benchmark Cloud ML Models for JCSTI:
  1. Cloud NLP Zone Classifier (TF-IDF + Calibrated LogisticRegression) -> cloud_nlp_pipeline.pkl
  2. 16-Feature Spatio-Temporal + Weather + Movement Risk ML Benchmark:
       - RandomForestClassifier
       - HistGradientBoostingClassifier
       - MLPClassifier (Neural Network)
     Selects best 5-Fold Stratified CV model, calibrates probabilities,
     and saves -> risk_rf_model.pkl
  3. Unsupervised Movement/Context Anomaly Detector (IsolationForest) -> anomaly_iforest.pkl
  4. Saves presentation evaluation plots:
       - model_benchmark.png
       - risk_confusion_matrix.png
       - risk_feature_importance.png
"""

import os
import warnings

os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RANCHI_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "RanchiZoneDataset"))
NLP_CSV = os.path.join(RANCHI_DIR, "zone_nlp_train.csv")
AREAS_CSV = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "data", "ranchi_areas.csv"))

NLP_MODEL_OUT = os.path.join(SCRIPT_DIR, "cloud_nlp_pipeline.pkl")
RISK_MODEL_OUT = os.path.join(SCRIPT_DIR, "risk_rf_model.pkl")
ANOMALY_MODEL_OUT = os.path.join(SCRIPT_DIR, "anomaly_iforest.pkl")

FEATURE_NAMES = [
    "dist_to_safety_m",
    "dist_to_red_m",
    "nearby_pois_500m",
    "matched_zone_id",
    "crowd_score",
    "traffic_level",
    "lighting_score",
    "cctv_available",
    "hour_of_day",
    "is_dark_outside",
    "weather_hazard",
    "time_area_mismatch",
    "schedule_mismatch",
    "dist_from_scheduled_m",
    "speed_kmh",
    "dwell_time_sec",
]

RANDOM_STATE = 42


def train_nlp_model():
    print("=" * 64)
    print("1. TRAINING CLOUD NLP ZONE CLASSIFIER")
    print("=" * 64)

    df = pd.read_csv(NLP_CSV).dropna()
    X = df["description"].astype(str).tolist()
    y = df["label"].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, max_features=1200)),
        ("clf", CalibratedClassifierCV(LogisticRegression(max_iter=1000, C=2.0), cv=3)),
    ])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    print(classification_report(y_test, preds, target_names=["Green(0)", "Yellow(1)", "Red(2)"], zero_division=0))

    joblib.dump(pipeline, NLP_MODEL_OUT)
    print(f"Saved Cloud NLP pipeline: {NLP_MODEL_OUT}\n")


def generate_grounded_risk_dataset(n_samples=6000):
    """
    Sample real spatial/POI attributes directly from the 671 Ranchi locations
    combined with realistic time, weather, schedule, speed, and dwell-time contexts.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    areas_df = pd.read_csv(AREAS_CSV)
    n_areas = len(areas_df)

    rows, labels = [], []
    normal_anomaly_rows = []

    for _ in range(n_samples):
        is_outside = rng.random() < 0.14
        row = areas_df.iloc[int(rng.integers(0, n_areas))]

        hour = int(rng.integers(0, 24))
        is_dark = 1 if (hour >= 18 or hour <= 5) else 0
        weather_hazard = float(rng.choice([0.0, 0.4, 0.85], p=[0.75, 0.18, 0.07]))
        schedule_mismatch = int(rng.choice([0, 1], p=[0.82, 0.18]))
        dist_sched = float(rng.uniform(400, 4500)) if schedule_mismatch else float(rng.uniform(0, 180))
        speed_kmh = float(rng.choice([
            rng.uniform(0.0, 6.5),    # walking / stationary
            rng.uniform(12.0, 45.0),  # city vehicle
            rng.uniform(55.0, 85.0),  # fast vehicle
        ], p=[0.68, 0.25, 0.07]))
        dwell_sec = float(rng.uniform(0, 900)) if speed_kmh < 3.0 else float(rng.uniform(0, 45))

        if is_outside:
            dist_safety = float(rng.uniform(600, 6500))
            dist_red = float(rng.uniform(300, 4000))
            pois_500m = int(rng.integers(0, 4))
            matched = -1
            area_cat = "outside"
            crowd = float(rng.uniform(0.05, 0.25) if is_dark else rng.uniform(0.15, 0.45))
            traffic = int(rng.choice([0, 1]))
            lighting = float(rng.uniform(0.15, 0.45) if is_dark else rng.uniform(0.40, 0.65))
            cctv = 0
        else:
            dist_safety = float(row["nearest_safety_m"])
            dist_red = float(row["nearest_red_m"])
            pois_500m = int(row["nearby_pois_500m"])
            matched = int(row["zone_id"])
            area_cat = str(row["area_category"])
            crowd = float(row["crowd_night"] if is_dark else row["crowd_day"])
            traffic = int(row["traffic_level"])
            lighting = float(row["lighting_score"])
            cctv = int(row["cctv_available"])

        time_mismatch = 1 if (is_dark and area_cat in ("park", "water_edge", "forest")) else 0

        # Ground-truth risk scoring logic
        if matched == 2 or time_mismatch == 1:
            label = 2
        elif is_outside and ((dist_red < 600 and is_dark) or (dist_safety > 3500 and is_dark)):
            label = 2
        elif schedule_mismatch and (is_dark or dist_sched > 1500 or dist_red < 600):
            label = 2
        elif weather_hazard >= 0.8 and is_dark and crowd < 0.35:
            label = 2
        elif dwell_sec > 360 and is_dark and matched != 0:
            label = 2
        elif matched == 0 and not schedule_mismatch and not (is_dark and crowd < 0.25 and lighting < 0.5):
            label = 0
        elif not is_dark and matched == 1 and area_cat == "park" and not schedule_mismatch:
            label = 0
        else:
            label = 1

        rows.append([
            dist_safety, dist_red, pois_500m, matched,
            crowd, traffic, lighting, cctv,
            hour, is_dark, weather_hazard, time_mismatch,
            schedule_mismatch, dist_sched, speed_kmh, dwell_sec,
        ])
        labels.append(label)

        # Normal telemetry distribution for IsolationForest training
        if label in (0, 1) and speed_kmh <= 45.0 and dwell_sec <= 300.0:
            normal_anomaly_rows.append([
                speed_kmh, dwell_sec, dist_safety, dist_red, is_dark, crowd
            ])

    return (
        np.asarray(rows, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        np.asarray(normal_anomaly_rows, dtype=np.float32),
    )


def train_and_benchmark_risk_models():
    print("=" * 64)
    print("2. BENCHMARKING 3 RISK ML MODELS (5-FOLD STRATIFIED CV)")
    print("=" * 64)

    X, y, X_normal = generate_grounded_risk_dataset(6000)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=16, random_state=RANDOM_STATE,
            class_weight="balanced", n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200, max_depth=8, learning_rate=0.08, random_state=RANDOM_STATE,
        ),
        "MLP_NeuralNet": Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=250, random_state=RANDOM_STATE)),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = {}

    for name, est in candidates.items():
        scores = cross_val_score(est, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        cv_scores[name] = (float(scores.mean()), float(scores.std()))
        print(f"  {name:22s} -> 5-Fold F1-Macro: {scores.mean() * 100:.2f}% (±{scores.std() * 100:.2f}%)")

    best_name = max(cv_scores, key=lambda k: cv_scores[k][0])
    print(f"\nWinner Model: {best_name} -> Calibrating probabilities...")

    calibrated_best = CalibratedClassifierCV(candidates[best_name], cv=3, method="isotonic")
    calibrated_best.fit(X_train, y_train)

    preds = calibrated_best.predict(X_test)
    test_f1 = f1_score(y_test, preds, average="macro")
    print(f"Test Macro-F1 ({best_name} Calibrated): {test_f1 * 100:.2f}%\n")
    print(classification_report(y_test, preds, target_names=["SAFE(0)", "CAUTION(1)", "UNSAFE(2)"], zero_division=0))

    joblib.dump(calibrated_best, RISK_MODEL_OUT)
    print(f"Saved calibrated Risk ML model: {RISK_MODEL_OUT}")

    # 3. Train IsolationForest Anomaly Detector
    print("\n" + "=" * 64)
    print("3. TRAINING ISOLATION FOREST ANOMALY DETECTOR")
    print("=" * 64)
    iso_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("iforest", IsolationForest(n_estimators=150, contamination=0.05, random_state=RANDOM_STATE)),
    ])
    iso_pipe.fit(X_normal)
    joblib.dump(iso_pipe, ANOMALY_MODEL_OUT)
    print(f"Saved Anomaly Detector ({len(X_normal)} normal samples): {ANOMALY_MODEL_OUT}")

    # 4. Generate Evaluation Plots for Presentation
    names = list(cv_scores.keys())
    means = [cv_scores[n][0] * 100 for n in names]
    stds = [cv_scores[n][1] * 100 for n in names]

    plt.figure(figsize=(7, 4.5), dpi=180)
    bars = plt.bar(names, means, yerr=stds, capsize=5, color=["#2563EB", "#16A34A", "#7C3AED"])
    plt.ylim(85, 101)
    plt.ylabel("5-Fold CV F1-Macro (%)")
    plt.title("JCSTI Risk ML Model Benchmark (16 Features)")
    for b, m in zip(bars, means):
        plt.text(b.get_x() + b.get_width() / 2, m + 0.4, f"{m:.2f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "model_benchmark.png"))
    plt.close()

    cm = confusion_matrix(y_test, preds, labels=[0, 1, 2])
    plt.figure(figsize=(6, 5), dpi=180)
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Risk ML Confusion Matrix ({best_name})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    cls_labels = ["SAFE", "CAUTION", "UNSAFE"]
    plt.xticks(range(3), cls_labels)
    plt.yticks(range(3), cls_labels)
    for r in range(3):
        for c in range(3):
            plt.text(c, r, cm[r, c], ha="center", va="center",
                     color="white" if cm[r, c] > cm.max() / 2 else "black", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "risk_confusion_matrix.png"))
    plt.close()

    perm = permutation_importance(calibrated_best, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
    order = np.argsort(perm.importances_mean)
    plt.figure(figsize=(8, 5.5), dpi=180)
    plt.barh([FEATURE_NAMES[i] for i in order], perm.importances_mean[order], color="#0284C7")
    plt.xlabel("Permutation Importance (Drop in Accuracy)")
    plt.title("Top Features Driving JCSTI Risk Prediction")
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "risk_feature_importance.png"))
    plt.close()
    print("Saved benchmark, confusion matrix, and feature importance PNGs.")


if __name__ == "__main__":
    train_nlp_model()
    train_and_benchmark_risk_models()
