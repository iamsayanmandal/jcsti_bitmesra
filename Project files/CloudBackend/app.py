"""
Hugging Face Spaces Entry Point (Gradio SDK + ZeroGPU compatible).
Provides:
  - Tab 1: Live GPS & Context ML Tester (Browser Geolocation + Hour Simulator + Ranchi Presets)
  - Tab 2: Saved Coordinates & Zones Table (70+ Ranchi & Custom Zones)
  - Tab 3: Parent Custom Zone Creator (Cloud NLP + BallTree update)
  - Tab 4: Per-Device Schedule Manager (10+ Devices)
  - FastAPI REST Endpoints (/telemetry, /zones, /schedule, /device/{id}/latest, /health, /docs)
"""

import gradio as gr
import pandas as pd

try:
    import spaces
    gpu_decorator = spaces.GPU
except Exception:
    def gpu_decorator(fn):
        return fn

from backend.main import (
    ScheduleCreateIn,
    TelemetryIn,
    ZoneCreateIn,
    api_router,
    campus_engine,
    create_zone,
    firebase,
    get_api_logs,
    get_schedule,
    receive_telemetry,
    set_schedule,
    zone_index,
)

ZONE_LABELS = {0: "GREEN", 1: "YELLOW", 2: "RED"}
_CAMPUS_LIGHT_MAP = {"dark": 0.1, "moderate": 0.5, "bright": 0.95}
_CAMPUS_CROWD_MAP = {"sunsan": 0.05, "low": 0.25, "medium": 0.55, "high": 0.90}


def format_status_html(res: dict) -> str:
    status = res["status"]
    if status == "UNSAFE":
        bg, border, badge = "#FEE2E2", "#DC2626", "#B91C1C"
    elif status == "CAUTION":
        bg, border, badge = "#FEF3C7", "#D97706", "#B45309"
    else:
        bg, border, badge = "#DCFCE7", "#16A34A", "#15803D"

    sched_line = ""
    if res.get("expected_place"):
        sched_badge = "MISMATCH!" if res.get("schedule_mismatch") else "ON SCHEDULE"
        sched_line = f"<div style='color:#334155; font-size:13px; margin-top:4px;'><b>Schedule ({res['expected_place']}):</b> {sched_badge}</div>"

    nearby_line = ""
    ng = res.get("nearest_green")
    ny = res.get("nearest_yellow")
    if res.get("zone") == "OUTSIDE_ZONES" or ng or ny:
        parts = []
        if ng:
            parts.append(f"<b>Nearest Green:</b> {ng['name']} ({ng['distance_m']} m)")
        if ny:
            parts.append(f"<b>Nearest Yellow:</b> {ny['name']} ({ny['distance_m']} m)")
        if parts:
            nearby_line = "<div style='color:#1E293B; font-size:13px; margin-top:6px; padding-top:6px; border-top:1px solid rgba(0,0,0,0.1);'>" + " &nbsp;|&nbsp; ".join(parts) + "</div>"

    reasons_html = ""
    if res.get("risk_reasons"):
        items = "".join(f"<li>{r}</li>" for r in res["risk_reasons"])
        reasons_html = f"<div style='color:#1E293B; font-size:13px; margin-top:6px;'><b>Why this Zone &amp; Status:</b><ul style='margin:4px 0 0 18px; padding:0;'>{items}</ul></div>"

    anom_tag = " | <b style='color:#B91C1C;'>ANOMALY DETECTED</b>" if res.get("anomaly_detected") else ""
    env_line = f"<div style='color:#334155; font-size:13px; margin-top:4px;'><b>Context:</b> {res.get('weather', 'Clear')} | Speed: {res.get('speed_kmh', 0.0)} km/h | Dwell: {res.get('dwell_sec', 0)}s{anom_tag}</div>"

    return f"""
    <div style="background:{bg}; border:2px solid {border}; border-radius:12px; padding:16px; font-family:sans-serif;">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
        <span style="background:{badge}; color:#fff; padding:4px 12px; border-radius:999px; font-weight:bold; font-size:14px;">
          {status}
        </span>
        <span style="color:#334155; font-size:13px;"><b>Smooth Risk:</b> {res['risk_score']} | <b>Buzzer:</b> {'ON (1)' if res['buzzer'] else 'OFF (0)'}</span>
      </div>
      <div style="color:#0F172A; font-size:16px; font-weight:bold;">Area: {res['area']} ({res.get('area_category', 'area')})</div>
      <div style="color:#334155; font-size:14px; margin-top:4px;"><b>Zone:</b> {res['zone']} ({res.get('match_type', 'EXACT_ZONE')})</div>
      {env_line}
      {sched_line}
      {reasons_html}
      {nearby_line}
    </div>
    """


@gpu_decorator
def ui_test_telemetry(device_id: str, lat: float, lng: float, gsr: float, fall: bool, sim_hour: int):
    res = receive_telemetry(
        TelemetryIn(
            device_id=(device_id or "VG_001").strip(),
            lat=float(lat),
            lng=float(lng),
            gsr=float(gsr),
            fall_flag=1 if fall else 0,
            simulate_hour=int(sim_hour),
        )
    )
    summary = (
        f"Status: {res['status']} | Zone: {res['zone']} | "
        f"Area: {res['area']} | Risk Score: {res['risk_score']} | "
        f"Schedule Mismatch: {res['schedule_mismatch']} | Buzzer: {res['buzzer']}"
    )
    return format_status_html(res), summary


@gpu_decorator
def api_telemetry_json(device_id: str, lat: float, lng: float, gsr: float, fall_flag: int):
    return receive_telemetry(
        TelemetryIn(
            device_id=(device_id or "VG_001").strip(),
            lat=float(lat),
            lng=float(lng),
            gsr=float(gsr),
            fall_flag=int(fall_flag),
        )
    )


def get_saved_zones_df(
    dataset_filter: str = "BIT Mesra Campus (138 Micro-Zones)",
    zone_filter: str = "ALL",
    search_text: str = "",
):
    q = (search_text or "").strip().lower()
    rows = []

    include_campus = dataset_filter != "Ranchi City (671 Zones)"
    include_ranchi = dataset_filter != "BIT Mesra Campus (138 Micro-Zones)"

    campus_total = len(campus_engine.rows) if campus_engine.enabled else 0
    ranchi_zones = zone_index.list_zones()

    if include_campus and campus_engine.enabled:
        for r in campus_engine.rows:
            zd = str(r.get("zone_day", "Yellow")).upper()
            zn = str(r.get("zone_night", zd)).upper()
            if zone_filter != "ALL" and zd != zone_filter and zn != zone_filter:
                continue
            name = r["name"]
            desc = str(r.get("notes", ""))
            kind = str(r.get("kind", "spot"))
            if q and q not in name.lower() and q not in desc.lower() and q not in kind.lower() and "mesra" not in q:
                continue
            zone_disp = zd if zd == zn else f"{zd} (D) / {zn} (N)"
            c_d = _CAMPUS_CROWD_MAP.get(str(r.get("crowd_day", "medium")).lower(), 0.55)
            c_n = _CAMPUS_CROWD_MAP.get(str(r.get("crowd_night", "low")).lower(), 0.25)
            light = _CAMPUS_LIGHT_MAP.get(str(r.get("lighting", "moderate")).lower(), 0.5)
            rows.append({
                "Dataset": "BIT Mesra",
                "Name": name,
                "Zone": zone_disp,
                "Category": f"campus_{kind}",
                "Latitude": round(float(r["lat"]), 6),
                "Longitude": round(float(r["lng"]), 6),
                "Radius (m)": int(float(r.get("radius_m", 30))),
                "Crowd (D/N)": f"{c_d}/{c_n}",
                "Light": light,
                "Device": "Campus Micro-Zone",
            })

    if include_ranchi:
        for z in ranchi_zones:
            z_name = ZONE_LABELS.get(int(z["label"]), "UNKNOWN")
            if zone_filter != "ALL" and z_name != zone_filter:
                continue
            if q and q not in z["name"].lower() and q not in z["description"].lower():
                continue
            rows.append({
                "Dataset": "Ranchi City",
                "Name": z["name"],
                "Zone": z_name,
                "Category": z.get("area_category", "area"),
                "Latitude": round(float(z["lat"]), 6),
                "Longitude": round(float(z["lng"]), 6),
                "Radius (m)": int(z["radius_m"]),
                "Crowd (D/N)": f"{z.get('crowd_day', 0.5)}/{z.get('crowd_night', 0.2)}",
                "Light": z.get("lighting_score", 0.5),
                "Device": z.get("device_id") or "Global",
            })

    total_in_scope = (campus_total if include_campus else 0) + (len(ranchi_zones) if include_ranchi else 0)
    df = pd.DataFrame(rows)
    count_msg = (
        f"Showing **{len(rows)}** of **{total_in_scope}** saved coordinates/zones "
        f"(BIT Mesra Micro-Zones: **{campus_total}** [25m-140m] | Ranchi City: **{len(ranchi_zones)}** [250m-400m])."
    )
    return count_msg, df


def ui_add_zone(device_id: str, name: str, lat: float, lng: float, radius_m: float, category: str, desc: str):
    if not name or not desc:
        return "Please enter both Area Name and Description.", *get_saved_zones_df()
    res = create_zone(
        ZoneCreateIn(
            device_id=(device_id or "").strip() or None,
            name=name.strip(),
            lat=float(lat),
            lng=float(lng),
            radius_m=float(radius_m),
            area_category=category,
            description=desc.strip(),
        )
    )
    z = res["zone"]
    msg = f"Saved '{z['name']}' -> NLP Classified as {z['zone']} (confidence: {z['nlp_confidence']})"
    count_msg, df = get_saved_zones_df()
    return msg, count_msg, df


def ui_add_schedule(device_id: str, place: str, lat: float, lng: float, radius_m: float, start_h: int, end_h: int):
    dev = (device_id or "VG_001").strip()
    set_schedule(
        ScheduleCreateIn(
            device_id=dev,
            place_name=place.strip(),
            lat=float(lat),
            lng=float(lng),
            radius_m=float(radius_m),
            start_hour=int(start_h),
            end_hour=int(end_h),
        )
    )
    rules = get_schedule(dev)["schedules"]
    return f"Saved schedule for {dev}! Total rules: {len(rules)}", pd.DataFrame(rules)


def get_live_monitor():
    data = get_api_logs()
    total = data["total_requests"]
    devices = data["connected_devices"]
    logs = data["logs"]

    if firebase.last_sync_ok is True:
        fs_badge = f"Firestore: SYNCED ({firebase.project_id} via {firebase.mode})"
    elif firebase.last_sync_ok is False:
        fs_badge = f"Firestore: ERROR ({firebase.last_error})"
    else:
        fs_badge = f"Firestore: READY ({firebase.project_id} via {firebase.mode})"

    if total > 0:
        conn_html = f"""
        <div style="background:#DCFCE7; border:2px solid #16A34A; border-radius:10px; padding:12px; font-family:sans-serif;">
          <b style="color:#15803D; font-size:15px;">CONNECTION ACTIVE</b>
          <span style="color:#1E293B; margin-left:12px;">Connected Devices: <b>{len(devices)}</b> | Recent Requests Logged: <b>{total}</b></span>
          <div style="color:#0F172A; font-size:13px; margin-top:4px;"><b>{fs_badge}</b></div>
        </div>
        """
    else:
        conn_html = f"""
        <div style="background:#FEF3C7; border:2px solid #D97706; border-radius:10px; padding:12px; font-family:sans-serif;">
          <b style="color:#B45309; font-size:15px;">WAITING FOR INCOMING REQUESTS</b>
          <span style="color:#1E293B; margin-left:12px;">Send GPS from the Android App, ESP32-S3, or Tab 1 to see live traffic here.</span>
          <div style="color:#0F172A; font-size:13px; margin-top:4px;"><b>{fs_badge}</b></div>
        </div>
        """

    dev_df = pd.DataFrame(devices) if devices else pd.DataFrame(columns=["Device ID", "Status", "Area", "Last Seen"])
    log_df = pd.DataFrame(logs) if logs else pd.DataFrame(columns=["Time (IST)", "Endpoint", "Device", "Incoming Request", "Outgoing Response", "Latency (ms)"])
    return conn_html, dev_df, log_df


GEOLOCATION_JS = """
() => new Promise((resolve) => {
    if (!navigator.geolocation) {
        resolve([23.428758, 85.423614, "Geolocation not supported by browser"]);
        return;
    }
    navigator.geolocation.getCurrentPosition(
        (pos) => resolve([
            Number(pos.coords.latitude.toFixed(6)),
            Number(pos.coords.longitude.toFixed(6)),
            "GPS Locked (accuracy +/-" + Math.round(pos.coords.accuracy) + "m)"
        ]),
        (err) => resolve([23.428758, 85.423614, "GPS Permission/Error: " + err.message]),
        { enableHighAccuracy: true, timeout: 10000 }
    );
})
"""


with gr.Blocks(title="JCSTI Cloud ML") as demo:
    gr.Markdown("# JCSTI: Cloud ML & Geofencing Control Panel")
    gr.Markdown(
        "671 Ranchi Locations + 138 BIT Mesra Micro-Zones (54 Polygons, 19-Feature Campus ML) | IsolationForest + Open-Meteo"
    )

    with gr.Tab("1. Live GPS & ML Tester"):
        with gr.Row():
            gps_btn = gr.Button("Use My Current GPS Location", variant="primary")
            preset_mesra = gr.Button("Hostel 8 Girls (Curfew 9PM)")
            preset_canteen = gr.Button("Apni Rasoi Canteen")
            preset_park = gr.Button("BIT Playground (Day=Safe, Night=Red)")
            preset_forest = gr.Button("Campus Forest Area #1")
            preset_ring = gr.Button("Ranchi Ring Road (Red)")

        gps_status = gr.Textbox(label="GPS Status", value="Click 'Use My Current GPS Location' or pick a Ranchi preset", interactive=False)

        with gr.Row():
            dev_in = gr.Textbox(label="Device ID", value="VG_001")
            lat_in = gr.Number(label="Latitude", value=23.428758, precision=6)
            lng_in = gr.Number(label="Longitude", value=85.423614, precision=6)
            gsr_in = gr.Number(label="GSR (Stress)", value=1850)
            sim_hour_in = gr.Slider(0, 23, value=14, step=1, label="Hour of Day (Test Day vs Night)")
            fall_in = gr.Checkbox(label="Simulate Fall", value=False)

        btn_tel = gr.Button("Run Cloud ML Risk Check", variant="primary")
        out_html = gr.HTML(label="ML Result Card")
        out_tel = gr.Textbox(label="Raw API Response")

        gps_btn.click(fn=None, inputs=None, outputs=[lat_in, lng_in, gps_status], js=GEOLOCATION_JS)
        preset_mesra.click(lambda: (23.415860, 85.441024, "Preset: BIT Mesra Hostel 8 (Girls Hostel, curfew 21:00)"), outputs=[lat_in, lng_in, gps_status])
        preset_canteen.click(lambda: (23.412523, 85.441671, "Preset: Apni Rasoi (Open 10:00-21:00)"), outputs=[lat_in, lng_in, gps_status])
        preset_park.click(lambda: (23.425763, 85.433685, "Preset: BIT Playground (Try Hour=14 vs Hour=22!)"), outputs=[lat_in, lng_in, gps_status])
        preset_forest.click(lambda: (23.421109, 85.439483, "Preset: Campus Forest Area #1"), outputs=[lat_in, lng_in, gps_status])
        preset_ring.click(lambda: (23.444470, 85.416538, "Preset: Ranchi Ring Road (Outside Campus)"), outputs=[lat_in, lng_in, gps_status])

        btn_tel.click(
            ui_test_telemetry,
            inputs=[dev_in, lat_in, lng_in, gsr_in, fall_in, sim_hour_in],
            outputs=[out_html, out_tel],
        )

        # Native Gradio 6 API endpoint for Android / ESP32 (/gradio_api/call/telemetry_json)
        api_json_out = gr.JSON(visible=False)
        api_fall_num = gr.Number(value=0, visible=False)
        api_trigger_btn = gr.Button("API", visible=False)
        api_trigger_btn.click(
            api_telemetry_json,
            inputs=[dev_in, lat_in, lng_in, gsr_in, api_fall_num],
            outputs=api_json_out,
            api_name="telemetry_json",
        )

    with gr.Tab("2. Saved Coordinates & Zones"):
        with gr.Row():
            dataset_dd = gr.Dropdown(
                choices=[
                    "BIT Mesra Campus (138 Micro-Zones)",
                    "ALL (BIT Mesra + Ranchi)",
                    "Ranchi City (671 Zones)",
                ],
                value="BIT Mesra Campus (138 Micro-Zones)",
                label="Dataset",
            )
            filter_dd = gr.Dropdown(choices=["ALL", "GREEN", "YELLOW", "RED"], value="ALL", label="Filter by Zone")
            search_in = gr.Textbox(label="Search Area / Keyword", placeholder="e.g. Hostel, Apni Rasoi, Ring Road...")
            refresh_btn = gr.Button("Refresh List")

        init_count, init_df = get_saved_zones_df()
        zones_count_md = gr.Markdown(init_count)
        zones_table = gr.Dataframe(value=init_df, interactive=False, wrap=True)

        refresh_btn.click(get_saved_zones_df, inputs=[dataset_dd, filter_dd, search_in], outputs=[zones_count_md, zones_table])
        dataset_dd.change(get_saved_zones_df, inputs=[dataset_dd, filter_dd, search_in], outputs=[zones_count_md, zones_table])
        filter_dd.change(get_saved_zones_df, inputs=[dataset_dd, filter_dd, search_in], outputs=[zones_count_md, zones_table])
        search_in.submit(get_saved_zones_df, inputs=[dataset_dd, filter_dd, search_in], outputs=[zones_count_md, zones_table])

    with gr.Tab("3. Add Parent Custom Zone (NLP)"):
        with gr.Row():
            z_gps_btn = gr.Button("Fill with My Current GPS Location")
            z_gps_status = gr.Textbox(label="GPS Helper", value="Optional: capture current GPS", interactive=False)
        with gr.Row():
            z_dev = gr.Textbox(label="Device ID (blank = global)", value="VG_001")
            z_name = gr.Textbox(label="Area Name", value="School Gate")
            z_cat = gr.Dropdown(
                choices=["campus", "market", "park", "residential", "highway", "safety_hub"],
                value="campus", label="Category"
            )
            z_lat = gr.Number(label="Latitude", value=23.4175, precision=6)
            z_lng = gr.Number(label="Longitude", value=85.4394, precision=6)
            z_rad = gr.Number(label="Radius (m)", value=250)
        z_desc = gr.Textbox(
            label="Area Description (NLP classifies Green / Yellow / Red)",
            value="crowded school gate with security guard and cctv",
        )
        btn_zone = gr.Button("Classify with NLP & Save Zone", variant="primary")
        out_zone = gr.Textbox(label="Saved Zone Result")

        z_gps_btn.click(fn=None, inputs=None, outputs=[z_lat, z_lng, z_gps_status], js=GEOLOCATION_JS)
        btn_zone.click(
            ui_add_zone,
            inputs=[z_dev, z_name, z_lat, z_lng, z_rad, z_cat, z_desc],
            outputs=[out_zone, zones_count_md, zones_table],
        )

    with gr.Tab("4. Per-Device Schedule (10+ Devices)"):
        with gr.Row():
            s_dev = gr.Textbox(label="Device ID", value="VG_001")
            s_place = gr.Textbox(label="Expected Place", value="BIT Mesra Campus")
            s_lat = gr.Number(label="Expected Latitude", value=23.428758, precision=6)
            s_lng = gr.Number(label="Expected Longitude", value=85.423614, precision=6)
            s_rad = gr.Number(label="Radius (m)", value=350)
        with gr.Row():
            s_start = gr.Slider(0, 23, value=9, step=1, label="Start Hour (IST)")
            s_end = gr.Slider(0, 23, value=17, step=1, label="End Hour (IST)")
        btn_sched = gr.Button("Save Device Schedule", variant="primary")
        out_sched_msg = gr.Textbox(label="Schedule Status")
        out_sched_df = gr.Dataframe(label="Active Schedules for Device", interactive=False)
        btn_sched.click(
            ui_add_schedule,
            inputs=[s_dev, s_place, s_lat, s_lng, s_rad, s_start, s_end],
            outputs=[out_sched_msg, out_sched_df],
        )

    with gr.Tab("5. Live Connection & Request Logs"):
        init_conn, init_devs, init_logs = get_live_monitor()
        conn_banner = gr.HTML(init_conn)
        refresh_logs_btn = gr.Button("Refresh Live Logs Now", variant="primary")
        gr.Markdown("### Connected Devices")
        conn_devices_df = gr.Dataframe(value=init_devs, interactive=False, wrap=True)
        gr.Markdown("### Incoming Requests & Outgoing Responses (Last 60)")
        req_logs_df = gr.Dataframe(value=init_logs, interactive=False, wrap=True)

        refresh_logs_btn.click(get_live_monitor, outputs=[conn_banner, conn_devices_df, req_logs_df])
        demo.load(get_live_monitor, outputs=[conn_banner, conn_devices_df, req_logs_df])
        try:
            timer = gr.Timer(3)
            timer.tick(get_live_monitor, outputs=[conn_banner, conn_devices_df, req_logs_df])
        except Exception:
            pass

if __name__ == "__main__":
    demo.launch(prevent_thread_lock=True)
    # Place FastAPI API routes BEFORE Gradio's catch-all route (both / and /gradio_api/jcsti)
    gradio_routes = list(demo.app.router.routes)
    demo.app.router.routes.clear()
    demo.app.include_router(api_router)
    demo.app.include_router(api_router, prefix="/gradio_api/jcsti")
    demo.app.router.routes.extend(gradio_routes)
    demo.block_thread()
