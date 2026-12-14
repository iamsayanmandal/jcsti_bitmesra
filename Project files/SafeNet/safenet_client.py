import os
import warnings

# Silence TensorFlow, oneDNN, and Python warnings before importing TF/joblib
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import collections
import logging
import socket
import threading
import time

import joblib
import numpy as np
import tensorflow as tf

tf.get_logger().setLevel(logging.ERROR)

DEFAULT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_FILE = os.path.join(DEFAULT_DIR, "model", "vitalguard_cnn.keras")
DEFAULT_SCALER_FILE = os.path.join(DEFAULT_DIR, "model", "sensor_scaler.pkl")

DEFAULT_LABELS = {
    1: "Falling",
    2: "Sitting",
    3: "Sleeping",
    4: "Standing",
    5: "Still",
    6: "Walking",
}


def parse_sample(line):
    """Parse one CSV sample line and return (six_model_features, gsr_value)."""
    fields = [part.strip() for part in line.split(",")]
    if len(fields) < 8:
        raise ValueError(f"Expected at least 8 comma-separated fields, got {len(fields)}")

    values = [float(fields[i]) for i in range(1, 7)]
    gsr = float(fields[-1])

    if not all(np.isfinite(value) for value in values) or not np.isfinite(gsr):
        raise ValueError("Non-finite sensor value")

    return values, gsr


class SafeNetMonitor:
    """Real-time UDP receiver and activity/GSR predictor."""

    def __init__(
        self,
        model_path=DEFAULT_MODEL_FILE,
        scaler_path=DEFAULT_SCALER_FILE,
        udp_ip="0.0.0.0",
        udp_port=5000,
        window_size=100,
        step_size=50,
        feature_count=6,
        labels=None,
        max_incomplete_frames=20,
    ):
        self.udp_ip = udp_ip
        self.udp_port = udp_port
        self.window_size = window_size
        self.step_size = step_size
        self.feature_count = feature_count
        self.labels = labels or DEFAULT_LABELS
        self.max_incomplete_frames = max_incomplete_frames

        self.model = tf.keras.models.load_model(model_path)
        self.scaler = joblib.load(scaler_path)

        expected_shape = (self.window_size, self.feature_count)
        if tuple(self.model.input_shape[1:]) != expected_shape:
            raise ValueError(
                f"Model input shape {self.model.input_shape} does not match "
                f"expected (None, {self.window_size}, {self.feature_count})"
            )

        self._sock = None
        self._running = False
        self._thread = None
        self._lock = threading.Lock()
        self._latest = (None, None)

    def _open_socket(self):
        if self._sock is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
            sock.bind((self.udp_ip, self.udp_port))
            sock.settimeout(0.2)
            self._sock = sock

    def stream(self):
        """
        Blocking generator that yields (label, gsr_value) every step_size samples.
        """
        self._open_socket()
        self._running = True

        frames = collections.OrderedDict()
        sample_buffer = collections.deque(maxlen=self.window_size)
        total_samples = 0
        next_prediction = self.window_size

        try:
            while self._running:
                try:
                    packet_data, address = self._sock.recvfrom(8192)
                except socket.timeout:
                    while len(frames) > self.max_incomplete_frames:
                        frames.popitem(last=False)
                    continue
                except OSError:
                    break

                try:
                    text = packet_data.decode("utf-8", errors="strict")

                    # Respond to ESP32 auto-discovery pings
                    if text.strip() == "DISCOVER_SAFENET":
                        self._sock.sendto(b"SAFENET_OK", address)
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

                    while len(frames) > self.max_incomplete_frames:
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

                        if total_samples >= next_prediction and len(sample_buffer) == self.window_size:
                            x = np.asarray(sample_buffer, dtype=np.float32)
                            x = self.scaler.transform(x).reshape(
                                1, self.window_size, self.feature_count
                            )

                            prediction = self.model.predict(x, verbose=0)[0]
                            predicted_class = int(np.argmax(prediction)) + 1
                            label = self.labels.get(predicted_class, f"Class {predicted_class}")

                            with self._lock:
                                self._latest = (label, gsr_value)

                            yield label, gsr_value
                            next_prediction += self.step_size

                except (ValueError, UnicodeDecodeError):
                    continue
        finally:
            self.close()

    def start(self, callback=None):
        """
        Run the monitor in a background thread.
        Optionally calls callback(label, gsr_value) on every prediction.
        """
        if self._thread and self._thread.is_alive():
            return

        def _worker():
            for label, gsr_value in self.stream():
                if callback:
                    callback(label, gsr_value)

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def get_latest(self):
        """Return the most recent (label, gsr_value) tuple, or (None, None) if none yet."""
        with self._lock:
            return self._latest

    def stop(self):
        """Stop streaming and close the UDP socket."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.close()

    def close(self):
        """Close the UDP socket if open."""
        self._running = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


if __name__ == "__main__":
    with SafeNetMonitor() as monitor:
        try:
            for label, gsr in monitor.stream():
                print(f"{label} | GSR: {gsr:.2f}", flush=True)
        except KeyboardInterrupt:
            pass