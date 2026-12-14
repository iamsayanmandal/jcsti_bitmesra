import collections
import socket
import time

UDP_IP = "0.0.0.0"
UDP_PORT = 5000
MAX_INCOMPLETE_FRAMES = 20
PRINT_ALL_SAMPLES = True  # Set to False to only print frame header + first/last sample


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind((UDP_IP, UDP_PORT))
    sock.settimeout(0.5)

    frames = collections.OrderedDict()
    last_frame_time = None

    print(f"Listening on UDP {UDP_IP}:{UDP_PORT}...")
    print("Waiting for DISCOVER_SAFENET or sensor frames (Ctrl+C to stop)...\n")

    try:
        while True:
            try:
                packet_data, address = sock.recvfrom(8192)
            except socket.timeout:
                while len(frames) > MAX_INCOMPLETE_FRAMES:
                    frames.popitem(last=False)
                continue

            text = packet_data.decode("utf-8", errors="replace").strip()
            if not text:
                continue

            # 1. Handle auto-discovery ping from Android app / ESP32
            if text == "DISCOVER_SAFENET":
                sock.sendto(b"SAFENET_OK", address)
                print(f"[DISCOVERY] Ping from {address[0]}:{address[1]} -> Sent SAFENET_OK")
                continue

            # 2. Parse FRAME header and sample lines
            lines = text.splitlines()
            header = [part.strip() for part in lines[0].split(",")]
            if len(header) != 5 or header[0] != "FRAME":
                print(f"[UNKNOWN PACKET] From {address}: {lines[0]}")
                continue

            try:
                frame_no = int(header[1])
                expected_samples = int(header[2])
                packet_index = int(header[3])
                total_packets = int(header[4])
            except ValueError:
                continue

            sample_lines = [line.strip() for line in lines[1:] if line.strip()]

            if frame_no not in frames:
                frames[frame_no] = {
                    "expected_samples": expected_samples,
                    "total_packets": total_packets,
                    "packets": {},
                    "sender": address,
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

            frame["packets"][packet_index] = sample_lines

            while len(frames) > MAX_INCOMPLETE_FRAMES:
                frames.popitem(last=False)

            # Wait until all 5 packets for this frame arrive
            if len(frame["packets"]) < total_packets:
                continue

            all_samples = []
            for idx in range(total_packets):
                all_samples.extend(frame["packets"][idx])
            del frames[frame_no]

            now = time.monotonic()
            dt_str = f"{now - last_frame_time:.3f}s" if last_frame_time else "first frame"
            last_frame_time = now

            print("=" * 72)
            print(
                f"FRAME #{frame_no} | Sender: {address[0]}:{address[1]} | "
                f"Samples: {len(all_samples)}/{expected_samples} | "
                f"Packets: {total_packets} | Interval: {dt_str}"
            )
            print("Columns: timestamp_ms, ax, ay, az, gx, gy, gz, temp, gsr")
            print("-" * 72)

            if PRINT_ALL_SAMPLES:
                for i, sample in enumerate(all_samples):
                    print(f"  [{i:02d}] {sample}")
            elif all_samples:
                print(f"  [00] {all_samples[0]}")
                print(f"  ... ({len(all_samples) - 2} more samples) ...")
                print(f"  [{len(all_samples) - 1:02d}] {all_samples[-1]}")

            print()

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        sock.close()


if __name__ == "__main__":
    main()