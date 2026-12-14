import collections
import csv
import os
import socket
import threading
import time

import cv2

CAMERA_ID = 0
WIDTH, HEIGHT = 854, 480
UDP_PORT = 5000
DATASET_DIR = "dataset"
SAMPLES_PER_FRAME = 50
MAX_INCOMPLETE_FRAMES = 20

running = True
sensor_ready = False
recording_active = False
sensor_buffer = []
lock = threading.Lock()


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def create_dataset_folder():
    base_dir = os.path.join(SCRIPT_DIR, DATASET_DIR)
    os.makedirs(base_dir, exist_ok=True)
    i = 0
    while os.path.exists(folder := os.path.join(base_dir, f"data{i}")):
        i += 1
    os.makedirs(folder)
    return folder


def parse_sample(line):
    v = [part.strip() for part in line.split(",")]
    if len(v) != 9:
        raise ValueError(f"Expected 9 fields, got {len(v)}")
    return [
        int(v[0]),
        float(v[1]),
        float(v[2]),
        float(v[3]),
        float(v[4]),
        float(v[5]),
        float(v[6]),
        float(v[7]),
        int(v[8]),  # GSR ADC value (0-4095)
    ]


def receive_sensor_data():
    global sensor_ready
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind(("0.0.0.0", UDP_PORT))
    sock.settimeout(0.1)

    frames = collections.OrderedDict()
    print(f"Listening on UDP port {UDP_PORT}...")

    while running:
        try:
            packet, address = sock.recvfrom(8192)
        except socket.timeout:
            while len(frames) > MAX_INCOMPLETE_FRAMES:
                frames.popitem(last=False)
            continue
        except OSError:
            break

        try:
            text = packet.decode("utf-8", errors="replace").strip()

            # Respond to ESP32 auto-discovery pings
            if text == "DISCOVER_SAFENET":
                sock.sendto(b"SAFENET_OK", address)
                continue

            lines = text.splitlines()
            if not lines:
                continue

            header = [part.strip() for part in lines[0].split(",")]
            if len(header) != 5 or header[0] != "FRAME":
                continue

            frame_number = int(header[1])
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

            if frame_number not in frames:
                frames[frame_number] = {
                    "expected_samples": expected_samples,
                    "total_packets": total_packets,
                    "packets": {},
                    "sender": address,
                }
            else:
                frames.move_to_end(frame_number)

            frame = frames[frame_number]
            if (
                frame["expected_samples"] != expected_samples
                or frame["total_packets"] != total_packets
                or frame["sender"] != address
            ):
                frames.pop(frame_number, None)
                continue

            frame["packets"].setdefault(packet_index, sample_lines)

            while len(frames) > MAX_INCOMPLETE_FRAMES:
                frames.popitem(last=False)

            if len(frame["packets"]) < total_packets:
                continue

            all_lines = []
            for idx in range(total_packets):
                all_lines.extend(frame["packets"][idx])
            del frames[frame_number]

            rows = []
            for line in all_lines:
                try:
                    rows.append(parse_sample(line))
                except ValueError:
                    continue

            if len(rows) != expected_samples:
                print(
                    f"WARNING: Frame {frame_number}: "
                    f"{len(rows)}/{expected_samples} samples"
                )
            if not rows:
                continue

            sensor_ready = True
            if recording_active:
                with lock:
                    sensor_buffer.extend(rows)
                print(f"Sensor frame {frame_number}: {len(rows)} samples")

        except (ValueError, UnicodeDecodeError):
            continue

    sock.close()


thread = threading.Thread(target=receive_sensor_data, daemon=True)
thread.start()

print("\n=============================================")
print("                DATA CAPTURE")
print("=============================================\n")
print("Waiting for ESP32 sensor data...")

while not sensor_ready:
    time.sleep(0.001)

print("Sensor data received.")

folder = create_dataset_folder()
video_file = os.path.join(folder, "video.mp4")
csv_file = os.path.join(folder, "sensor_data.csv")
gsr_csv_file = os.path.join(folder, "gsr_data.csv")

print(f"\nDataset folder: {folder}")

cap = cv2.VideoCapture(CAMERA_ID)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

if not cap.isOpened():
    print("Camera could not be opened.")
    running = False
    thread.join(timeout=1)
    exit()

print("Camera opened.")
print(f"Resolution: {WIDTH} x {HEIGHT}")
print("\nPress Q or ESC to stop recording.")

# ============================================================
# PREPARE SYNCHRONIZED RECORDING
# ============================================================

with lock:
    sensor_buffer.clear()

cap.grab()
time.sleep(0.05)

with lock:
    sensor_buffer.clear()

recording_active = True
recording_start = time.perf_counter()
frames = []

print("\n==============================")
print("RECORDING STARTED")
print("==============================")

last_report = recording_start
last_sensor_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    now = time.perf_counter()
    elapsed = now - recording_start

    frame = cv2.resize(frame, (WIDTH, HEIGHT))
    cv2.putText(
        frame,
        f"Time: {elapsed:.2f}s",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        "RECORDING",
        (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2,
    )

    frames.append(frame.copy())
    cv2.imshow("VitalGuardAI - Recording", frame)

    if now - last_report >= 1:
        with lock:
            current = len(sensor_buffer)
        print(
            f"Sensor samples last second: {current - last_sensor_count:3d} "
            f"| Total: {current}"
        )
        last_sensor_count = current
        last_report = now

    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
        break

recording_end = time.perf_counter()
recording_duration = recording_end - recording_start

recording_active = False
cap.release()
cv2.destroyAllWindows()

time.sleep(0.1)
running = False
thread.join(timeout=1)

with lock:
    raw_sensor = list(sensor_buffer)

# ============================================================
# ALIGN SENSOR DATA TO RECORDING INTERVAL
# ============================================================

if raw_sensor:
    sensor_start_ts = raw_sensor[0][0]
    recording_sensor_end_ts = sensor_start_ts + recording_duration * 1000
    raw_sensor = [row for row in raw_sensor if row[0] <= recording_sensor_end_ts]

sensor_count = len(raw_sensor)

# ============================================================
# SENSOR STATISTICS
# ============================================================

if sensor_count >= 2:
    first_timestamp = raw_sensor[0][0]
    last_timestamp = raw_sensor[-1][0]
    sensor_duration = (last_timestamp - first_timestamp) / 1000
    sensor_rate = (sensor_count - 1) / sensor_duration if sensor_duration > 0 else 0
else:
    first_timestamp = last_timestamp = 0
    sensor_duration = sensor_rate = 0

# ============================================================
# TIMESTAMP GAP CHECK
# ============================================================

largest_gap_ms = 0
gaps_over_25ms = 0

for i in range(1, len(raw_sensor)):
    gap = raw_sensor[i][0] - raw_sensor[i - 1][0]
    largest_gap_ms = max(largest_gap_ms, gap)
    if gap > 25:
        gaps_over_25ms += 1

# ============================================================
# SAVE VIDEO
# ============================================================

print("\nCreating video...")

frame_count = len(frames)
video_fps = frame_count / recording_duration if recording_duration > 0 else 30

writer = cv2.VideoWriter(
    video_file, cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (WIDTH, HEIGHT)
)

if writer.isOpened():
    for frame in frames:
        writer.write(frame)
    writer.release()
else:
    print("ERROR: Could not create video.")

video_duration = frame_count / video_fps if video_fps > 0 else 0

# ============================================================
# SAVE CSVs (IMU + GSR)
# ============================================================

print("Creating CSVs...")

with open(csv_file, "w", newline="") as file:
    csv_writer = csv.writer(file)
    csv_writer.writerow(
        [
            "esp_timestamp_ms",
            "accel_x",
            "accel_y",
            "accel_z",
            "gyro_x",
            "gyro_y",
            "gyro_z",
            "temperature",
        ]
    )
    csv_writer.writerows(row[:8] for row in raw_sensor)

with open(gsr_csv_file, "w", newline="") as file:
    gsr_writer = csv.writer(file)
    gsr_writer.writerow(["esp_timestamp_ms", "gsr"])
    gsr_writer.writerows([row[0], row[8]] for row in raw_sensor)

# ============================================================
# RESULT
# ============================================================

print("\n=============================================")
print("           RECORDING FINISHED")
print("=============================================")
print(f"\nDataset folder       : {folder}")
print(f"Video file           : {video_file}")
print(f"IMU CSV file         : {csv_file}")
print(f"GSR CSV file         : {gsr_csv_file}")

print("\nVIDEO")
print("---------------------------------------------")
print(f"Frames recorded      : {frame_count}")
print(f"Recording time       : {recording_duration:.3f} sec")
print(f"Actual FPS           : {video_fps:.3f}")
print(f"Video duration       : {video_duration:.3f} sec")

print("\nSENSOR")
print("---------------------------------------------")
print(f"Raw sensor samples   : {sensor_count}")
print("Expected rate        : 50 Hz")
print(f"Sensor duration      : {sensor_duration:.3f} sec")
print(f"Actual sensor rate   : {sensor_rate:.3f} Hz")

print("\nESP TIMESTAMP CHECK")
print("---------------------------------------------")

if raw_sensor:
    print(f"First ESP timestamp  : {first_timestamp} ms")
    print(f"Last ESP timestamp   : {last_timestamp} ms")
    print(f"Largest timestamp gap: {largest_gap_ms} ms")
    print(f"Gaps greater than 25ms: {gaps_over_25ms}")
else:
    print("No sensor data received.")

print("\n=============================================")
print("Dataset saved successfully.")
print("=============================================")