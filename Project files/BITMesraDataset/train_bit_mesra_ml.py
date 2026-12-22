"""
Train & Benchmark Dedicated BIT Mesra Campus Micro-Zone ML Model
using bit_mesra_master_features.csv (138 real campus places & roads).

Uses node/spatial-grouped StratifiedGroupKFold (5-fold) so the same
building/road never leaks across train and test splits!

Outputs:
  - bit_mesra_campus_model.pkl
  - campus_benchmark.png
  - campus_confusion_matrix.png
  - campus_feature_importance.png
"""

import csv
import math
import os
import re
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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER_CSV = os.path.join(SCRIPT_DIR, "bit_mesra_master_features.csv")
MODEL_OUT = os.path.join(SCRIPT_DIR, "bit_mesra_campus_model.pkl")

ZONE_MAP = {"Green": 0, "Yellow": 1, "Red": 2}
LIGHT_MAP = {"dark": 0.1, "moderate": 0.5, "bright": 0.95}
CROWD_MAP = {"sunsan": 0.05, "low": 0.25, "medium": 0.55, "high": 0.90}

FEATURE_NAMES = [
    "distance_to_nearest_building",
    "distance_to_hostel",
    "distance_to_health_centre",
    "distance_to_river",
    "distance_to_forest",
    "building_density_150m",
    "nearest_road_distance",
    "road_length_m",
    "road_connectivity",
    "distance_to_campus_boundary",
    "has_cctv",
    "has_guard",
    "lighting_score",
    "crowd_score",
    "hour_of_day",
    "is_night",
    "is_weekend",
    "is_class_hour",
    "open_canteens_250m",
]

RANDOM_STATE = 42


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def parse_hours_range(oh_str):
    m = re.search(r"(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})", oh_str or "")
    if not m:
        return None
    return int(m.group(1)), int(m.group(3))


def count_open_canteens(lat, lng, hour, canteen_anchors):
    cnt = 0
    for clat, clng, sh, eh in canteen_anchors:
        if sh <= hour < eh and haversine_m(lat, lng, clat, clng) <= 250.0:
            cnt += 1
    return cnt


def build_campus_training_data():
    df = pd.read_csv(MASTER_CSV)
    canteen_anchors = []
    for _, r in df.iterrows():
        rng_h = parse_hours_range(str(r.get("opening_hours", "")))
        if rng_h:
            canteen_anchors.append((float(r["lat"]), float(r["lng"]), rng_h[0], rng_h[1]))

    rng = np.random.default_rng(RANDOM_STATE)
    X_rows, y_rows, groups = [], [], []

    # Generate multi-time & day/weekend samples per campus location, grouped by spatial cell
    sample_hours = [2, 7, 10, 14, 18, 20, 22, 23]

    for idx, row in df.iterrows():
        lat, lng = float(row["lat"]), float(row["lng"])
        spatial_group = f"{round(lat, 3)}_{round(lng, 3)}"  # ~110m spatial block grouping

        base_spatial = [
            float(row["distance_to_nearest_building"]),
            float(row["distance_to_hostel"]),
            float(row["distance_to_health_centre"]),
            float(row["distance_to_river"]),
            float(row["distance_to_forest"]),
            int(row["building_density_150m"]),
            float(row["nearest_road_distance"]),
            float(row["road_length_m"]),
            int(row["road_connectivity"]),
            float(row["distance_to_campus_boundary"]),
            int(row["has_cctv"]),
            int(row["has_guard"]),
            LIGHT_MAP.get(str(row["lighting"]).strip().lower(), 0.5),
        ]

        z_day = ZONE_MAP[str(row["zone_day"]).strip()]
        z_night = ZONE_MAP[str(row["zone_night"]).strip()]
        c_day = CROWD_MAP.get(str(row["crowd_day"]).strip().lower(), 0.5)
        c_night = CROWD_MAP.get(str(row["crowd_night"]).strip().lower(), 0.2)
        kind = str(row["kind"])

        for hour in sample_hours:
            for is_weekend in (0, 1):
                is_night = 1 if (hour >= 19 or hour <= 5) else 0
                is_class = 1 if (not is_weekend and 8 <= hour < 17) else 0
                open_c = count_open_canteens(lat, lng, hour, canteen_anchors)

                # Slight realistic GPS & crowd jitter
                jitter = lambda v, scale=3.0: max(0.0, v + float(rng.normal(0.0, scale)))
                crowd = c_night if is_night else (c_day * (0.75 if is_weekend and kind == "academic" else 1.0))

                # Determine label from ground-truth day/night + weekend academic context
                if is_night:
                    label = z_night
                elif is_weekend and kind == "academic" and z_day == 0:
                    label = 1  # Academic blocks quieter on weekends
                else:
                    label = z_day

                feat = [
                    jitter(base_spatial[0], 2.0),
                    jitter(base_spatial[1], 3.0),
                    jitter(base_spatial[2], 3.0),
                    jitter(base_spatial[3], 3.0),
                    jitter(base_spatial[4], 3.0),
                    base_spatial[5],
                    jitter(base_spatial[6], 2.0),
                    base_spatial[7],
                    base_spatial[8],
                    jitter(base_spatial[9], 3.0),
                    base_spatial[10],
                    base_spatial[11],
                    base_spatial[12],
                    round(float(crowd), 3),
                    hour,
                    is_night,
                    is_weekend,
                    is_class,
                    open_c,
                ]
                X_rows.append(feat)
                y_rows.append(label)
                groups.append(spatial_group)

    return (
        np.asarray(X_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.int32),
        np.asarray(groups),
    )


def main():
    print("=" * 64)
    print("BIT MESRA CAMPUS MICRO-ZONE ML (SPATIAL GROUPED 5-FOLD CV)")
    print("=" * 64)

    X, y, groups = build_campus_training_data()
    print(f"Samples: {len(X)} | Features: {X.shape[1]} | Spatial Groups: {len(np.unique(groups))}")
    print("Class counts:", dict(zip(["Green(0)", "Yellow(1)", "Red(2)"], np.bincount(y).tolist())))

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(sgkf.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    g_train = groups[train_idx]

    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=220, max_depth=14, random_state=RANDOM_STATE,
            class_weight="balanced", n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=180, max_depth=6, learning_rate=0.07, random_state=RANDOM_STATE,
        ),
        "MLP_NeuralNet": Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=RANDOM_STATE)),
        ]),
    }

    inner_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = {}

    print("\nBenchmarking on Unseen Spatial Campus Blocks:")
    for name, est in candidates.items():
        scores = cross_val_score(est, X_train, y_train, groups=g_train, cv=inner_cv, scoring="f1_macro", n_jobs=-1)
        cv_scores[name] = (float(scores.mean()), float(scores.std()))
        print(f"  {name:22s} -> Spatial CV F1-Macro: {scores.mean() * 100:.2f}% (±{scores.std() * 100:.2f}%)")

    best_name = max(cv_scores, key=lambda k: cv_scores[k][0])
    print(f"\nWinner: {best_name} -> Fitting calibrated model on full training split...")

    calibrated = CalibratedClassifierCV(candidates[best_name], cv=3, method="isotonic")
    calibrated.fit(X_train, y_train)

    preds = calibrated.predict(X_test)
    test_f1 = f1_score(y_test, preds, average="macro")
    print(f"Held-Out Unseen Campus Blocks F1-Macro: {test_f1 * 100:.2f}%\n")
    print(classification_report(y_test, preds, target_names=["Green(0)", "Yellow(1)", "Red(2)"], zero_division=0))

    # Refit final calibrated model on ALL campus data for deployment
    final_model = CalibratedClassifierCV(candidates[best_name], cv=3, method="isotonic")
    final_model.fit(X, y)
    joblib.dump(final_model, MODEL_OUT)
    print(f"Saved BIT Mesra Campus ML Model: {MODEL_OUT}")

    # Save charts
    names = list(cv_scores.keys())
    means = [cv_scores[n][0] * 100 for n in names]
    stds = [cv_scores[n][1] * 100 for n in names]

    plt.figure(figsize=(7, 4.5), dpi=180)
    bars = plt.bar(names, means, yerr=stds, capsize=5, color=["#2563EB", "#16A34A", "#7C3AED"])
    plt.ylim(50, 105)
    plt.ylabel("Spatial-Grouped CV F1-Macro (%)")
    plt.title("BIT Mesra Campus ML Benchmark (Unseen Spatial Blocks)")
    for b, m in zip(bars, means):
        plt.text(b.get_x() + b.get_width() / 2, m + 1.2, f"{m:.2f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "campus_benchmark.png"))
    plt.close()

    cm = confusion_matrix(y_test, preds, labels=[0, 1, 2])
    plt.figure(figsize=(6, 5), dpi=180)
    plt.imshow(cm, cmap="Greens")
    plt.title(f"BIT Mesra Unseen-Block Confusion Matrix ({best_name})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    lbls = ["Green", "Yellow", "Red"]
    plt.xticks(range(3), lbls)
    plt.yticks(range(3), lbls)
    for r in range(3):
        for c in range(3):
            plt.text(c, r, cm[r, c], ha="center", va="center",
                     color="white" if cm[r, c] > cm.max() / 2 else "black", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "campus_confusion_matrix.png"))
    plt.close()

    perm = permutation_importance(calibrated, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
    order = np.argsort(perm.importances_mean)
    plt.figure(figsize=(8.5, 6), dpi=180)
    plt.barh([FEATURE_NAMES[i] for i in order], perm.importances_mean[order], color="#059669")
    plt.xlabel("Permutation Importance (Accuracy Drop)")
    plt.title("Top Features Driving BIT Mesra Campus Risk Model")
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "campus_feature_importance.png"))
    plt.close()
    print("Saved campus_benchmark.png, campus_confusion_matrix.png, campus_feature_importance.png.")


if __name__ == "__main__":
    main()
