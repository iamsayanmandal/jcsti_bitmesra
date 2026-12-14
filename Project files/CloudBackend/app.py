"""
Hugging Face Spaces Entry Point (Gradio SDK + ZeroGPU compatible).
Uses demo.launch() so HF Spaces manages the port/proxy cleanly, and mounts
all FastAPI REST endpoints (/telemetry, /zones, /device/{id}/latest, /health)
onto Gradio's internal FastAPI app.
"""

import gradio as gr

try:
    import spaces
    gpu_decorator = spaces.GPU
except Exception:
    def gpu_decorator(fn):
        return fn

from backend.main import (
    TelemetryIn,
    ZoneCreateIn,
    api_router,
    create_zone,
    receive_telemetry,
)


@gpu_decorator
def ui_test_telemetry(device_id: str, lat: float, lng: float, gsr: float, fall: bool):
    res = receive_telemetry(
        TelemetryIn(
            device_id=device_id.strip() or "VG_001",
            lat=float(lat),
            lng=float(lng),
            gsr=float(gsr),
            fall_flag=1 if fall else 0,
        )
    )
    return (
        f"Status: {res['status']} | Zone: {res['zone']} | "
        f"Area: {res['area']} | Risk Score: {res['risk_score']} | Buzzer: {res['buzzer']}"
    )


def ui_add_zone(device_id: str, name: str, lat: float, lng: float, radius_m: float, desc: str):
    res = create_zone(
        ZoneCreateIn(
            device_id=device_id.strip() or None,
            name=name.strip(),
            lat=float(lat),
            lng=float(lng),
            radius_m=float(radius_m),
            description=desc.strip(),
        )
    )
    z = res["zone"]
    return f"Saved '{z['name']}' -> NLP Zone: {z['zone']} (confidence: {z['nlp_confidence']})"


with gr.Blocks(title="VitalGuard-AI Cloud ML") as demo:
    gr.Markdown("# VitalGuard-AI Cloud ML & Geofencing Server")
    gr.Markdown(
        "REST API endpoints active: **`/telemetry`**, **`/zones`**, **`/device/{id}/latest`**, **`/health`**, **`/docs`**"
    )

    with gr.Tab("Test Hardware Telemetry (POST /telemetry)"):
        with gr.Row():
            dev_in = gr.Textbox(label="Device ID", value="VG_001")
            lat_in = gr.Number(label="Latitude", value=23.444470)
            lng_in = gr.Number(label="Longitude", value=85.416538)
            gsr_in = gr.Number(label="GSR", value=1900)
            fall_in = gr.Checkbox(label="Fall Detected", value=False)
        btn_tel = gr.Button("Send Coordinate to ML Engine", variant="primary")
        out_tel = gr.Textbox(label="Cloud ML Response")
        btn_tel.click(
            ui_test_telemetry,
            inputs=[dev_in, lat_in, lng_in, gsr_in, fall_in],
            outputs=out_tel,
        )

    with gr.Tab("Parent Custom Zone (POST /zones)"):
        with gr.Row():
            z_dev = gr.Textbox(label="Device ID (blank = global)", value="VG_001")
            z_name = gr.Textbox(label="Area Name", value="School Gate")
            z_lat = gr.Number(label="Latitude", value=23.4175)
            z_lng = gr.Number(label="Longitude", value=85.4394)
            z_rad = gr.Number(label="Radius (m)", value=250)
        z_desc = gr.Textbox(
            label="Area Description (NLP classifies this)",
            value="crowded school gate with security guard and cctv",
        )
        btn_zone = gr.Button("Classify with NLP & Save Zone", variant="primary")
        out_zone = gr.Textbox(label="Saved Zone Result")
        btn_zone.click(
            ui_add_zone,
            inputs=[z_dev, z_name, z_lat, z_lng, z_rad, z_desc],
            outputs=out_zone,
        )

if __name__ == "__main__":
    demo.launch(prevent_thread_lock=True)
    demo.app.include_router(api_router)
    demo.block_thread()
