"""
VitalGuardAI: prepare sensor data and train the CNN in one run.

Required input in the same directory:
    sensor_data_labeled.csv

Outputs:
    vitalguard_cnn.keras
    sensor_scaler.pkl
    feature_config.txt
    training_dataset.npz
    confusion_matrix.png
    training_accuracy.png
    training_loss.png

Run:
    python train_vitalguard.py
"""

import os
import random
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix


# ----------------------------- Configuration -----------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(SCRIPT_DIR, "sensor_data_labeled_combined.csv")

WINDOW_SIZE = 100
FEATURE_COLUMNS = [
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
]
LABEL_COLUMN = "label"
WINDOW_COLUMN = "window_id"

EPOCHS = 100
BATCH_SIZE = 8
RANDOM_STATE = 42

MODEL_OUTPUT = os.path.join(SCRIPT_DIR, "vitalguard_cnn.keras")
SCALER_OUTPUT = os.path.join(SCRIPT_DIR, "sensor_scaler.pkl")
CONFIG_OUTPUT = os.path.join(SCRIPT_DIR, "feature_config.txt")
DATASET_OUTPUT = os.path.join(SCRIPT_DIR, "training_dataset.npz")


# ------------------------------- Reproducibility --------------------------

os.environ["PYTHONHASHSEED"] = str(RANDOM_STATE)
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


def main():
    print("=" * 65)
    print("VITALGUARDAI - DATA PREPARATION AND CNN TRAINING")
    print("=" * 65)
    print("CSV path:", CSV_FILE)

    # 1. Load and validate CSV
    if not os.path.isfile(CSV_FILE):
        raise FileNotFoundError(
            f"\nDataset not found:\n{CSV_FILE}\n\n"
            "Place sensor_data_labeled.csv in the same folder as this script."
        )

    df = pd.read_csv(CSV_FILE)
    print(f"\nCSV rows: {len(df)}")
    print("Columns:", list(df.columns))

    required = FEATURE_COLUMNS + [LABEL_COLUMN, WINDOW_COLUMN]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required CSV columns: {missing}")

    if df.empty:
        raise ValueError("The CSV dataset is empty.")

    if df[required].isnull().any().any():
        null_counts = df[required].isnull().sum()
        raise ValueError(
            "Missing values found in required columns:\n"
            + null_counts[null_counts > 0].to_string()
        )

    # Features must be numeric.
    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="raise")

    if "esp_timestamp_ms" in df.columns:
        df = df.sort_values(
            [WINDOW_COLUMN, "esp_timestamp_ms"]
        ).reset_index(drop=True)
    else:
        df = df.sort_values(WINDOW_COLUMN).reset_index(drop=True)

    # 2. Convert each window into exactly 100 samples x 6 channels.
    print("\n" + "=" * 65)
    print("BUILDING WINDOWS")
    print("=" * 65)

    X_list, y_list, window_ids = [], [], []

    for window_id, group in df.groupby(WINDOW_COLUMN, sort=True):
        labels = group[LABEL_COLUMN].unique()
        if len(labels) != 1:
            raise ValueError(
                f"Window {window_id} has multiple labels: {labels.tolist()}"
            )

        sensor_data = group[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        label = labels[0]

        if len(sensor_data) < WINDOW_SIZE:
            print(
                f"Window {window_id}: {len(sensor_data)} samples; "
                f"padding to {WINDOW_SIZE}"
            )
            padding = np.zeros(
                (WINDOW_SIZE - len(sensor_data), len(FEATURE_COLUMNS)),
                dtype=np.float32,
            )
            sensor_data = np.vstack([sensor_data, padding])
        elif len(sensor_data) > WINDOW_SIZE:
            print(
                f"Window {window_id}: {len(sensor_data)} samples; "
                f"using first {WINDOW_SIZE}"
            )
            sensor_data = sensor_data[:WINDOW_SIZE]

        X_list.append(sensor_data)
        y_list.append(label)
        window_ids.append(window_id)

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list)
    window_ids = np.asarray(window_ids)

    if len(X) < 3:
        raise ValueError(
            "At least 3 windows are required to create train, validation, "
            "and test splits. More windows are strongly recommended."
        )

    # This training script maps labels 1..6 to CNN output indices 0..5.
    expected_labels = {1, 2, 3, 4, 5, 6}
    actual_labels = set(np.unique(y).tolist())
    unexpected = actual_labels - expected_labels
    if unexpected:
        raise ValueError(
            "This CNN expects labels 1..6 (Falling, Sitting, Sleeping, "
            f"Standing, Still, Walking). Unexpected labels: {unexpected}"
        )
    if len(actual_labels) < 2:
        raise ValueError("Training requires at least two different classes.")

    print("\nX shape:", X.shape, "(windows, samples, sensor channels)")
    print("Labels:", dict(zip(*np.unique(y, return_counts=True))))

    # 3. Split by window, never by individual sensor rows.
    # Stratification can fail if any class has too few windows, so report it
    # clearly rather than silently changing the split.
    try:
        X_train, X_temp, y_train, y_temp, id_train, id_temp = train_test_split(
            X, y, window_ids,
            test_size=0.30,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        X_val, X_test, y_val, y_test, id_val, id_test = train_test_split(
            X_temp, y_temp, id_temp,
            test_size=0.50,
            random_state=RANDOM_STATE,
            stratify=y_temp,
        )
    except ValueError as exc:
        raise ValueError(
            "Could not create stratified train/validation/test splits. "
            "Add more labeled windows per class (ideally enough for each "
            "class to appear in all three splits), then run again. "
            f"Original error: {exc}"
        ) from exc

    print("\nTrain windows:", len(X_train))
    print("Validation windows:", len(X_val))
    print("Test windows:", len(X_test))

    # 4. Normalize using training data only.
    scaler = StandardScaler()
    n_channels = len(FEATURE_COLUMNS)

    X_train_flat = X_train.reshape(-1, n_channels)
    X_val_flat = X_val.reshape(-1, n_channels)
    X_test_flat = X_test.reshape(-1, n_channels)

    scaler.fit(X_train_flat)
    X_train = scaler.transform(X_train_flat).reshape(X_train.shape).astype(np.float32)
    X_val = scaler.transform(X_val_flat).reshape(X_val.shape).astype(np.float32)
    X_test = scaler.transform(X_test_flat).reshape(X_test.shape).astype(np.float32)

    # Keep prepared arrays and scaler for reproducibility/runtime use.
    np.savez_compressed(
        DATASET_OUTPUT,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        train_window_ids=id_train,
        val_window_ids=id_val,
        test_window_ids=id_test,
    )
    joblib.dump(scaler, SCALER_OUTPUT)

    with open(CONFIG_OUTPUT, "w", encoding="utf-8") as file:
        file.write("Runtime input features\n======================\n")
        for feature in FEATURE_COLUMNS:
            file.write(feature + "\n")
        file.write(
            f"\nWindow size: {WINDOW_SIZE}\n"
            f"Number of channels: {n_channels}\n"
            "Sensor rate: 50 Hz\n"
            "Expected input shape: (100, 6)\n"
            "Label mapping: 1=Falling, 2=Sitting, 3=Sleeping, "
            "4=Standing, 5=Still, 6=Walking\n"
        )

    # 5. Class weights and CNN.
    classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced", classes=classes, y=y_train
    )
    class_weights = {
        int(label) - 1: float(weight)
        for label, weight in zip(classes, weights)
    }

    print("\nClass weights:", class_weights)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(WINDOW_SIZE, n_channels)),
        tf.keras.layers.Conv1D(32, 7, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Dropout(0.25),

        tf.keras.layers.Conv1D(64, 5, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Dropout(0.30),

        tf.keras.layers.Conv1D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dropout(0.35),

        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(6, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_OUTPUT, monitor="val_loss", save_best_only=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=6, min_lr=1e-6
        ),
    ]

    print("\n" + "=" * 65)
    print("TRAINING CNN")
    print("=" * 65)

    history = model.fit(
        X_train, y_train.astype(np.int64) - 1,
        validation_data=(X_val, y_val.astype(np.int64) - 1),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # Load the best checkpoint (minimum validation loss), then evaluate.
    model = tf.keras.models.load_model(MODEL_OUTPUT)
    test_loss, test_accuracy = model.evaluate(
        X_test, y_test.astype(np.int64) - 1, verbose=0
    )

    probabilities = model.predict(X_test, verbose=0)
    predicted = np.argmax(probabilities, axis=1) + 1

    print("\n" + "=" * 65)
    print("TEST RESULTS")
    print("=" * 65)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")

    print("\nPredictions:")
    for actual, pred, prob, window_id in zip(
        y_test, predicted, probabilities, id_test
    ):
        print(
            f"Window {window_id} | Actual: {actual} | Predicted: {pred} | "
            f"Confidence: {np.max(prob) * 100:.2f}%"
        )

    class_names = [
        "Falling", "Sitting", "Sleeping",
        "Standing", "Still", "Walking",
    ]
    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test, predicted,
        labels=[1, 2, 3, 4, 5, 6],
        target_names=class_names,
        zero_division=0,
    ))

    cm = confusion_matrix(y_test, predicted, labels=[1, 2, 3, 4, 5, 6])
    print("Confusion matrix:\n", cm)

    # 6. Save diagnostic plots without requiring an interactive display.
    plt.figure(figsize=(7, 6))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Activity")
    plt.ylabel("Actual Activity")
    plt.xticks(range(6), class_names, rotation=30, ha="right")
    plt.yticks(range(6), class_names)
    for row in range(6):
        for col in range(6):
            plt.text(col, row, cm[row, col], ha="center", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(history.history["accuracy"], label="Train")
    plt.plot(history.history["val_accuracy"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "training_accuracy.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(history.history["loss"], label="Train")
    plt.plot(history.history["val_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "training_loss.png"), dpi=150)
    plt.close()

    print("\n" + "=" * 65)
    print("TRAINING COMPLETE")
    print("=" * 65)
    print("Trained model:", MODEL_OUTPUT)
    print("Scaler:", SCALER_OUTPUT)
    print("Feature config:", CONFIG_OUTPUT)
    print("Prepared dataset:", DATASET_OUTPUT)
    print("Confusion matrix:", os.path.join(SCRIPT_DIR, "confusion_matrix.png"))
    print("Accuracy plot:", os.path.join(SCRIPT_DIR, "training_accuracy.png"))
    print("Loss plot:", os.path.join(SCRIPT_DIR, "training_loss.png"))
    print("\nModel input shape: (None, 100, 6)")
    print("Output classes: 0..5 correspond to labels 1..6 in the CSV.")
    print("=" * 65)


if __name__ == "__main__":
    main()
