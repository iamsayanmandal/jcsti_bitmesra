"""
Convert the pre-trained VitalGuard 1D CNN (vitalguard_cnn.keras) and
StandardScaler (sensor_scaler.pkl) to TFLite + a single C++ header
(motion_model_data.h) ready for ESP32-S3.
"""

import os
import tempfile
import warnings
import zipfile

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import tensorflow as tf

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(SCRIPT_DIR, "vitalguard_cnn.keras")
SCALER_FILE = os.path.join(SCRIPT_DIR, "sensor_scaler.pkl")
TFLITE_OUT = os.path.join(SCRIPT_DIR, "vitalguard_cnn.tflite")
HEADER_OUT = os.path.join(SCRIPT_DIR, "motion_model_data.h")


def build_vitalguard_cnn():
    """Exact architecture from Train.py for cross-version weight loading."""
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(100, 6)),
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


def load_motion_model(path):
    try:
        return tf.keras.models.load_model(path, compile=False)
    except Exception:
        # Fallback when .keras was saved with a newer Keras version
        model = build_vitalguard_cnn()
        with zipfile.ZipFile(path, "r") as zf, tempfile.TemporaryDirectory() as tmpdir:
            weights_path = zf.extract("model.weights.h5", tmpdir)
            model.load_weights(weights_path)
        return model


def write_c_header(tflite_bytes, mean_vals, scale_vals, path):
    hex_lines = []
    for i in range(0, len(tflite_bytes), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in tflite_bytes[i:i + 12])
        hex_lines.append("  " + chunk)
    model_array = ",\n".join(hex_lines)

    mean_str = ", ".join(f"{v:.8f}f" for v in mean_vals)
    std_str = ", ".join(f"{v:.8f}f" for v in scale_vals)

    content = f"""#ifndef MOTION_MODEL_DATA_H
#define MOTION_MODEL_DATA_H

#include <stddef.h>

// Auto-generated TinyML 1D CNN Motion Classifier
// Labels (0..5): 0=Falling, 1=Sitting, 2=Sleeping, 3=Standing, 4=Still, 5=Walking
const unsigned int motion_model_tflite_len = {len(tflite_bytes)};
alignas(8) const unsigned char motion_model_tflite[] = {{
{model_array}
}};

// StandardScaler parameters for [accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z]
const float MOTION_SCALER_MEAN[6] = {{ {mean_str} }};
const float MOTION_SCALER_STD[6]  = {{ {std_str} }};

#endif // MOTION_MODEL_DATA_H
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def main():
    model = load_motion_model(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_bytes = converter.convert()

    with open(TFLITE_OUT, "wb") as f:
        f.write(tflite_bytes)

    write_c_header(tflite_bytes, scaler.mean_, scaler.scale_, HEADER_OUT)

    rng = np.random.default_rng(42)
    sample = rng.normal(size=(1, 100, 6)).astype(np.float32)
    keras_pred = model.predict(sample, verbose=0)[0]

    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]
    interpreter.set_tensor(in_idx, sample)
    interpreter.invoke()
    tflite_pred = interpreter.get_tensor(out_idx)[0]

    max_diff = float(np.max(np.abs(keras_pred - tflite_pred)))
    print(f"Saved TFLite model: {TFLITE_OUT} ({len(tflite_bytes) / 1024:.2f} KB)")
    print(f"Saved C++ Header  : {HEADER_OUT}")
    print(f"Keras vs TFLite max probability diff: {max_diff:.7f}")


if __name__ == "__main__":
    main()
