import socket
from safenet_client import SafeNetMonitor

OTHER_DEVICE_PORT = 5001  # Must be different from SafeNet's port 5000


def on_safenet_prediction(label, gsr):
    """Runs in the background every second when SafeNet predicts."""
    print(f"[SafeNet :5000] Activity: {label} | GSR: {gsr:.2f}", flush=True)


def main():
    # 1. Start SafeNet listener in the background (UDP port 5000)
    monitor = SafeNetMonitor(udp_port=5000)
    monitor.start(callback=on_safenet_prediction)

    # 2. Open a separate socket for your other Wi-Fi device (UDP port 5001)
    other_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    other_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    other_sock.bind(("0.0.0.0", OTHER_DEVICE_PORT))
    other_sock.settimeout(0.5)

    print(f"Hello! SafeNet listening on :5000, Other Device listening on :{OTHER_DEVICE_PORT}")

    try:
        while True:
            try:
                data, addr = other_sock.recvfrom(4096)
                message = data.decode("utf-8", errors="replace").strip()

                # Grab the most recent SafeNet reading to pair with the other device's data
                label, gsr = monitor.get_latest()
                print(
                    f"[Other Device {addr[0]}] Data: {message} "
                    f"| Latest SafeNet -> {label}, GSR: {gsr}",
                    flush=True,
                )
            except socket.timeout:
                continue

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        other_sock.close()
        monitor.stop()
        print("Stopped cleanly.")


if __name__ == "__main__":
    main()