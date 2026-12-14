"""
Train a lightweight TinyML NLP Zone Classifier (Green=0, Yellow=1, Red=2)
from zone_nlp_train.csv and export it for ESP32-S3:
  - zone_nlp_model.keras
  - zone_nlp_model.tflite
  - nlp_model_data.h   (C array + vocabulary for ESP32-S3)
"""

import os
import re
import warnings

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(SCRIPT_DIR, "zone_nlp_train.csv")
KERAS_OUT = os.path.join(SCRIPT_DIR, "zone_nlp_model.keras")
TFLITE_OUT = os.path.join(SCRIPT_DIR, "zone_nlp_model.tflite")
HEADER_OUT = os.path.join(SCRIPT_DIR, "nlp_model_data.h")

LABEL_NAMES = ["Green", "Yellow", "Red"]
MAX_VOCAB = 128
RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


def clean_text(text):
    return re.findall(r"[a-z]+", str(text).lower())


def vectorize_texts(texts, vocab):
    vocab_index = {word: idx for idx, word in enumerate(vocab)}
    x = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        for token in clean_text(text):
            if token in vocab_index:
                x[row_idx, vocab_index[token]] = 1.0
    return x


def write_c_header(tflite_bytes, vocab, path):
    hex_lines = []
    for i in range(0, len(tflite_bytes), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in tflite_bytes[i:i + 12])
        hex_lines.append("  " + chunk)
    model_array = ",\n".join(hex_lines)

    vocab_entries = ",\n".join(f'  "{word}"' for word in vocab)

    content = f"""#ifndef NLP_MODEL_DATA_H
#define NLP_MODEL_DATA_H

#include <stddef.h>

// Auto-generated TinyML NLP Zone Classifier (0=Green, 1=Yellow, 2=Red)
const unsigned int nlp_model_tflite_len = {len(tflite_bytes)};
alignas(8) const unsigned char nlp_model_tflite[] = {{
{model_array}
}};

const int NLP_VOCAB_SIZE = {len(vocab)};
const char* const NLP_VOCAB[{len(vocab)}] = {{
{vocab_entries}
}};

#endif // NLP_MODEL_DATA_H
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def main():
    df = pd.read_csv(CSV_FILE).dropna()
    texts = df["description"].astype(str).tolist()
    labels = df["label"].astype(int).to_numpy()

    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        texts, labels, test_size=0.20, random_state=RANDOM_STATE, stratify=labels
    )

    vectorizer = CountVectorizer(
        binary=True,
        lowercase=True,
        token_pattern=r"[a-z]+",
        max_features=MAX_VOCAB,
    )
    vectorizer.fit(X_train_txt)
    vocab = sorted(vectorizer.vocabulary_.keys())

    X_train = vectorize_texts(X_train_txt, vocab)
    X_test = vectorize_texts(X_test_txt, vocab)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(len(vocab),)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(3, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=60,
        batch_size=8,
        verbose=0,
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    preds = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print(f"Vocab size: {len(vocab)} words")
    print(f"Test accuracy: {acc * 100:.2f}% (loss: {loss:.4f})\n")
    print(classification_report(y_test, preds, target_names=LABEL_NAMES, zero_division=0))

    # Save Keras model
    model.save(KERAS_OUT)

    # Convert to TFLite (float32 is already tiny ~15-20 KB and 100% TFLite Micro compatible)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_bytes = converter.convert()
    with open(TFLITE_OUT, "wb") as f:
        f.write(tflite_bytes)

    write_c_header(tflite_bytes, vocab, HEADER_OUT)

    print(f"Saved Keras model : {KERAS_OUT}")
    print(f"Saved TFLite model: {TFLITE_OUT} ({len(tflite_bytes) / 1024:.2f} KB)")
    print(f"Saved C++ Header  : {HEADER_OUT}")

    # Test on unseen custom parent sentences
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]

    unseen = [
        "crowded college gate with security guards and cctv",
        "quiet residential street after 9 pm with moderate lights",
        "lonely dark highway near river, no street lights, unsafe",
    ]
    print("\nUnseen Parent-Defined Zone Tests (TFLite):")
    for sentence in unseen:
        vec = vectorize_texts([sentence], vocab)
        interpreter.set_tensor(in_idx, vec)
        interpreter.invoke()
        probs = interpreter.get_tensor(out_idx)[0]
        cls = int(np.argmax(probs))
        print(f"  '{sentence}'\n    -> {LABEL_NAMES[cls]} ({probs[cls] * 100:.1f}%)")


if __name__ == "__main__":
    main()
