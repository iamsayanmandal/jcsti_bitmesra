import os
import warnings

# Silence TensorFlow, oneDNN, and Python warnings before importing TF/joblib
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import logging
import socket
import time
import collections

import numpy as np
import tensorflow as tf
import joblib

tf.get_logger().setLevel(logging.ERROR)

# ---------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------
DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(DIR, "model", "vitalguard_cnn.keras")
SCALER_FILE = os.path.join(DIR, "model", "sensor_scaler.pkl")

UDP_IP = "0.0.0.0"
UDP_PORT = 5000

SAMPLE_RATE = 50
WINDOW_SIZE = 100       # 2 seconds at 50 Hz
STEP_SIZE = 50          # predict every 1 second
FEATURE_COUNT = 6

LABELS = {
    1: "Falling",
    2: "Sitting",
    3: "Sleeping",
    4: "Standing",
    5: "Still",
    6: "Walking",
}

MAX_INCOMPLETE_FRAMES = 20


def parse_sample(line):
    """Parse one CSV sample line and return (six_model_features, gsr_value)."""
    fields = [part.strip() for part in line.split(",")]
    if len(fields) < 8:
        raise ValueError(f"Expected at least 8 comma-separated fields, got {len(fields)}")

    values = [float(fields[i]) for i in range(1, 7)]
    gsr = float(fields[-1])  # Last field is the appended GSR ADC value

    if not all(np.isfinite(value) for value in values) or not np.isfinite(gsr):
        raise ValueError("Non-finite sensor value")

    return values, gsr


def main():
    model = tf.keras.models.load_model(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)

    expected_shape = (WINDOW_SIZE, FEATURE_COUNT)
    if tuple(model.input_shape[1:]) != expected_shape:
        raise ValueError(
            f"Model input shape {model.input_shape} does not match "
            f"expected (None, {WINDOW_SIZE}, {FEATURE_COUNT})"
        )

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind((UDP_IP, UDP_PORT))
    sock.settimeout(0.2)

    frames = collections.OrderedDict()
    sample_buffer = collections.deque(maxlen=WINDOW_SIZE)
    total_samples = 0
    next_prediction = WINDOW_SIZE

    try:
        while True:
            try:
                packet_data, address = sock.recvfrom(8192)
            except socket.timeout:
                while len(frames) > MAX_INCOMPLETE_FRAMES:
                    frames.popitem(last=False)
                continue

            try:
                text = packet_data.decode("utf-8", errors="strict")

                # Respond to ESP32 auto-discovery pings
                if text.strip() == "DISCOVER_SAFENET":
                    sock.sendto(b"SAFENET_OK", address)
                    continue

                lines = text.splitlines()
                if not lines:
                    continue

                header = lines[0].strip().split(",")
                if len(header) != 5 or header[0] != "FRAME":
                    continue

                frame_no = int(header[1])
                expected_samples = int(header[2])
                packet_index = int(header[3])
                total_packets = int(header[4])

                if (
                    expected_samples <= 0
                    or total_packets <= 0
                    or not 0 <= packet_index < total_packets
                ):
                    continue

                sample_lines = [line.strip() for line in lines[1:] if line.strip()]

                if frame_no not in frames:
                    frames[frame_no] = {
                        "expected_samples": expected_samples,
                        "total_packets": total_packets,
                        "packets": {},
                        "sender": address,
                        "created": time.monotonic(),
                    }
                else:
                    frames.move_to_end(frame_no)

                frame = frames[frame_no]

                if (
                    frame["expected_samples"] != expected_samples
                    or frame["total_packets"] != total_packets
                    or frame["sender"] != address
                ):
                    frames.pop(frame_no, None)
                    continue

                frame["packets"].setdefault(packet_index, sample_lines)

                while len(frames) > MAX_INCOMPLETE_FRAMES:
                    frames.popitem(last=False)

                if len(frame["packets"]) < total_packets:
                    continue

                all_lines = []
                for index in range(total_packets):
                    all_lines.extend(frame["packets"][index])

                del frames[frame_no]

                if len(all_lines) != expected_samples:
                    continue

                for sample_line in all_lines:
                    try:
                        features, gsr_value = parse_sample(sample_line)
                    except (ValueError, IndexError):
                        continue

                    sample_buffer.append(features)
                    total_samples += 1

                    if total_samples >= next_prediction and len(sample_buffer) == WINDOW_SIZE:
                        x = np.asarray(sample_buffer, dtype=np.float32)
                        x = scaler.transform(x).reshape(1, WINDOW_SIZE, FEATURE_COUNT)

                        prediction = model.predict(x, verbose=0)[0]
                        predicted_class = int(np.argmax(prediction)) + 1
                        label = LABELS.get(predicted_class, f"Class {predicted_class}")

                        print(f"{label} | GSR: {gsr_value:.2f}", flush=True)

                        next_prediction += STEP_SIZE

            except (ValueError, UnicodeDecodeError):
                continue

    except KeyboardInterrupt:
        pass
    finally:
        sock.close()


if __name__ == "__main__":
    main()