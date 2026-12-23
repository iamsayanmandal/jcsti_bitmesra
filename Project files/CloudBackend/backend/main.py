"""
JCSTI Cloud Backend (FastAPI + 16-Feature Calibrated HistGradientBoosting +
IsolationForest Anomaly ML + Open-Meteo Live Weather/Sunset + BallTree + EMA Smoothing)
"""

import collections
import json
import math
import os
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import joblib
import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.campus_engine import CampusEngine
from backend.firebase_service import FirebaseService
from backend.geofence import ZoneIndex

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ML_DIR = os.path.join(BASE_DIR, "ml_models")
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

RANCHI_CSV = os.environ.get(
    "RANCHI_AREAS_CSV",
    os.path.abspath(os.path.join(BASE_DIR, "..", "RanchiZoneDataset", "ranchi_areas_enriched.csv")),
)
if not os.path.isfile(RANCHI_CSV):
    RANCHI_CSV = os.path.join(DATA_DIR, "ranchi_areas.csv")

NLP_MODEL_PATH = os.path.join(ML_DIR, "cloud_nlp_pipeline.pkl")
RISK_MODEL_PATH = os.path.join(ML_DIR, "risk_rf_model.pkl")
ANOMALY_MODEL_PATH = os.path.join(ML_DIR, "anomaly_iforest.pkl")
CAMPUS_MASTER_CSV = os.path.join(DATA_DIR, "bit_mesra_master_features.csv")
CAMPUS_POLYGONS_GEOJSON = os.path.join(DATA_DIR, "bit_mesra_polygons.geojson")
CAMPUS_MODEL_PATH = os.path.join(ML_DIR, "bit_mesra_campus_model.pkl")

ZONE_NAMES = {0: "GREEN", 1: "YELLOW", 2: "RED"}
RISK_NAMES = {0: "SAFE", 1: "CAUTION", 2: "UNSAFE"}
ALERT_COOLDOWN_SEC = 60
WEATHER_CACHE_TTL_SEC = 900  # 15 min cache

app = FastAPI(
    title="JCSTI Cloud ML API",
    description="Scalable Multi-Device Geofencing + Calibrated HistGradientBoosting + IsolationForest + Open-Meteo + FCM",
    version="3.0.0",
)
api_router = APIRouter()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

nlp_model = joblib.load(NLP_MODEL_PATH)
risk_model = joblib.load(RISK_MODEL_PATH)
anomaly_model = joblib.load(ANOMALY_MODEL_PATH) if os.path.isfile(ANOMALY_MODEL_PATH) else None
firebase = FirebaseService(local_store_path=os.path.join(DATA_DIR, "local_store.json"))
zone_index = ZoneIndex()
campus_engine = CampusEngine(CAMPUS_MASTER_CSV, CAMPUS_POLYGONS_GEOJSON, CAMPUS_MODEL_PATH)

# Per-device isolated runtime state & per-device schedules
device_state: Dict[str, Dict] = {}
device_schedules: Dict[str, List[Dict]] = {}
request_logs: collections.deque = collections.deque(maxlen=60)
geocode_cache: Dict[str, str] = {}
weather_cache: Dict[str, Dict] = {}


def record_api_log(endpoint: str, device_id: str, req_summary: str, res_summary: str, start_ts: float) -> None:
    ist_str = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%H:%M:%S")
    latency_ms = round((time.time() - start_ts) * 1000.0, 1)
    request_logs.appendleft({
        "Time (IST)": ist_str,
        "Endpoint": endpoint,
        "Device": device_id or "Global",
        "Incoming Request": req_summary,
        "Outgoing Response": res_summary,
        "Latency (ms)": latency_ms,
    })


def reverse_geocode_osm(lat: float, lng: float) -> Optional[str]:
    """Cached free OSM Nominatim reverse geocoding (110m grid cache)."""
    key = f"{round(lat, 3)}_{round(lng, 3)}"
    if key in geocode_cache:
        return geocode_cache[key]
    try:
        url = f"https://nominatim.openstreetmap.org/reverse?lat={lat}&lon={lng}&format=json&zoom=16"
        req = urllib.request.Request(url, headers={"User-Agent": "JCSTI-CloudML/3.0"})
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            addr = data.get("address", {})
            parts = [
                addr.get("road") or addr.get("neighbourhood") or addr.get("suburb"),
                addr.get("city_district") or addr.get("city") or addr.get("town"),
            ]
            label = ", ".join(p for p in parts if p) or data.get("display_name", "").split(",")[0]
            if label:
                geocode_cache[key] = label
                return label
    except Exception:
        pass
    return None


def get_live_weather_context(lat: float, lng: float, ist_hour: int) -> Dict:
    """
    Fetch live is_day (exact seasonal sunrise/sunset) & precipitation/fog hazard
    from free Open-Meteo API, cached for 15 minutes per ~5 km grid.
    """
    now = time.time()
    key = f"{round(lat, 2)}_{round(lng, 2)}"
    cached = weather_cache.get(key)
    if cached and (now - cached["ts"]) < WEATHER_CACHE_TTL_SEC:
        return cached["data"]

    fallback_dark = 1 if (ist_hour >= 18 or ist_hour <= 5) else 0
    default_ctx = {"is_dark": fallback_dark, "weather_hazard": 0.0, "weather_label": "Clear"}

    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat:.4f}&longitude={lng:.4f}"
            "&current=is_day,precipitation,weather_code&timezone=Asia%2FKolkata"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "JCSTI-CloudML/3.0"})
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            cur = json.loads(resp.read().decode("utf-8")).get("current", {})
            is_day = int(cur.get("is_day", 0 if fallback_dark else 1))
            precip = float(cur.get("precipitation", 0.0))
            wcode = int(cur.get("weather_code", 0))

            if precip >= 4.0 or wcode >= 80:
                hazard, wlabel = 0.85, "Heavy Rain/Storm"
            elif precip > 0.2 or wcode in (45, 48, 51, 53, 55, 61, 63):
                hazard, wlabel = 0.40, "Rain/Fog"
            else:
                hazard, wlabel = 0.0, "Clear"

            ctx = {"is_dark": 1 - is_day, "weather_hazard": hazard, "weather_label": wlabel}
            weather_cache[key] = {"ts": now, "data": ctx}
            return ctx
    except Exception:
        return default_ctx


def load_all_zones() -> None:
    zones = []
    if os.path.isfile(RANCHI_CSV):
        zones.extend(ZoneIndex.load_csv_zones(RANCHI_CSV))
    zones.extend(firebase.load_custom_zones())
    zone_index.rebuild(zones)


load_all_zones()


# ---------------------- Request Schemas ----------------------
class TelemetryIn(BaseModel):
    device_id: str = Field(..., example="VG_001")
    lat: float = Field(..., ge=-90.0, le=90.0, example=23.444470)
    lng: float = Field(..., ge=-180.0, le=180.0, example=85.416538)
    gsr: float = Field(default=0.0, example=1850.0)
    fall_flag: int = Field(default=0, ge=0, le=1)
    activity: Optional[str] = Field(default=None, example="Walking")
    simulate_hour: Optional[int] = Field(default=None, ge=0, le=23, description="Optional IST hour override for testing")


class ZoneCreateIn(BaseModel):
    device_id: Optional[str] = Field(default=None, example="VG_001")
    name: str = Field(..., example="School Gate Area")
    lat: float = Field(..., ge=-90.0, le=90.0, example=23.417569)
    lng: float = Field(..., ge=-180.0, le=180.0, example=85.439409)
    radius_m: float = Field(default=250.0, ge=20.0, le=5000.0)
    description: str = Field(..., example="crowded school gate with security guard and cctv")
    area_category: str = Field(default="residential", example="campus")
    force_zone: Optional[str] = Field(default=None, description="Optional override: GREEN, YELLOW, RED")


class ScheduleCreateIn(BaseModel):
    device_id: str = Field(..., example="VG_001")
    place_name: str = Field(..., example="BIT Mesra Campus")
    lat: float = Field(..., ge=-90.0, le=90.0, example=23.428758)
    lng: float = Field(..., ge=-180.0, le=180.0, example=85.423614)
    radius_m: float = Field(default=350.0, ge=50.0, le=5000.0)
    start_hour: int = Field(..., ge=0, le=23, example=9)
    end_hour: int = Field(..., ge=0, le=23, example=17)


class TokenRegisterIn(BaseModel):
    device_id: str = Field(..., example="VG_001")
    fcm_token: str = Field(..., example="fcm_device_token_here")
    owner_name: str = Field(default="", example="Parent")


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def check_device_schedule(device_id: str, lat: float, lng: float, hour: int) -> Dict:
    rules = device_schedules.get(device_id, [])
    for rule in rules:
        s_h, e_h = rule["start_hour"], rule["end_hour"]
        in_window = (s_h <= hour < e_h) if s_h <= e_h else (hour >= s_h or hour < e_h)
        if in_window:
            dist = haversine_m(lat, lng, rule["lat"], rule["lng"])
            mismatch = 1 if dist > rule["radius_m"] else 0
            return {
                "active": True,
                "expected_place": rule["place_name"],
                "mismatch": mismatch,
                "dist_m": round(dist, 1),
            }
    return {"active": False, "expected_place": None, "mismatch": 0, "dist_m": 0.0}


# ---------------------- API Endpoints ----------------------
@api_router.get("/health")
def health():
    return {
        "status": "ok",
        "service": "JCSTI Cloud ML v3.1 (671 Ranchi + 138 BIT Mesra Micro-Zones)",
        "zones_loaded": len(zone_index.list_zones()),
        "campus_zones_loaded": len(campus_engine.rows) if campus_engine.enabled else 0,
        "active_devices": len(device_state),
        "schedules_configured": sum(len(v) for v in device_schedules.values()),
        "firebase_connected": firebase.enabled,
        "firebase_mode": firebase.mode,
        "firebase_project": firebase.project_id,
        "firebase_last_sync_ok": firebase.last_sync_ok,
        "firebase_last_error": firebase.last_error,
    }


@api_router.post("/device/register-token")
def register_token(payload: TokenRegisterIn):
    firebase.register_fcm_token(payload.device_id, payload.fcm_token, payload.owner_name)
    return {"status": "registered", "device_id": payload.device_id}


@api_router.post("/schedule")
def set_schedule(payload: ScheduleCreateIn):
    t0 = time.time()
    rules = device_schedules.setdefault(payload.device_id, [])
    entry = payload.model_dump()
    rules.append(entry)
    record_api_log(
        "POST /schedule",
        payload.device_id,
        f"{payload.place_name} ({payload.start_hour}:00-{payload.end_hour}:00)",
        f"Saved ({len(rules)} rules)",
        t0,
    )
    return {"status": "saved", "device_id": payload.device_id, "schedule": entry}


@api_router.get("/schedule/{device_id}")
def get_schedule(device_id: str):
    return {"device_id": device_id, "schedules": device_schedules.get(device_id, [])}


@api_router.post("/zones")
def create_zone(payload: ZoneCreateIn):
    t0 = time.time()
    probs = nlp_model.predict_proba([payload.description])[0]
    nlp_label = int(np.argmax(probs))
    nlp_conf = float(probs[nlp_label])

    if payload.force_zone and payload.force_zone.upper() in ("GREEN", "YELLOW", "RED"):
        label_map = {"GREEN": 0, "YELLOW": 1, "RED": 2}
        final_label = label_map[payload.force_zone.upper()]
    else:
        final_label = nlp_label

    zone_obj = {
        "zone_id": f"custom_{int(time.time() * 1000)}",
        "device_id": payload.device_id,
        "name": payload.name,
        "lat": payload.lat,
        "lng": payload.lng,
        "radius_m": payload.radius_m,
        "label": final_label,
        "zone": ZONE_NAMES[final_label],
        "area_category": payload.area_category,
        "nearby_pois_500m": 3 if final_label == 0 else (2 if final_label == 1 else 0),
        "crowd_day": 0.8 if final_label == 0 else (0.5 if final_label == 1 else 0.2),
        "crowd_night": 0.5 if final_label == 0 else (0.2 if final_label == 1 else 0.05),
        "traffic_level": 1,
        "lighting_score": 0.85 if final_label == 0 else (0.5 if final_label == 1 else 0.2),
        "cctv_available": 1 if final_label == 0 else 0,
        "nlp_confidence": round(nlp_conf, 3),
        "description": payload.description,
        "source": "parent_app",
    }

    firebase.save_custom_zone(zone_obj)
    zone_index.add_zone(zone_obj)
    record_api_log(
        "POST /zones",
        payload.device_id or "Global",
        f"{payload.name} ({payload.lat:.4f}, {payload.lng:.4f})",
        f"NLP={zone_obj['zone']} ({zone_obj['nlp_confidence']})",
        t0,
    )
    return {"status": "saved", "zone": zone_obj}


def _campus_rows_as_zones() -> List[Dict]:
    if not campus_engine.enabled:
        return []
    label_map = {"GREEN": 0, "YELLOW": 1, "RED": 2}
    light_map = {"dark": 0.1, "moderate": 0.5, "bright": 0.95}
    crowd_map = {"sunsan": 0.05, "low": 0.25, "medium": 0.55, "high": 0.90}
    out = []
    for r in campus_engine.rows:
        zd = str(r.get("zone_day", "Yellow")).upper()
        zn = str(r.get("zone_night", zd)).upper()
        lbl = label_map.get(zd, 1)
        out.append({
            "zone_id": r["node_id"],
            "device_id": None,
            "name": r["name"],
            "lat": float(r["lat"]),
            "lng": float(r["lng"]),
            "radius_m": int(float(r.get("radius_m", 30))),
            "label": lbl,
            "zone": zd,
            "zone_day": zd,
            "zone_night": zn,
            "area_category": f"campus_{r.get('kind', 'spot')}",
            "crowd_day": crowd_map.get(str(r.get("crowd_day", "medium")).lower(), 0.55),
            "crowd_night": crowd_map.get(str(r.get("crowd_night", "low")).lower(), 0.25),
            "lighting_score": light_map.get(str(r.get("lighting", "moderate")).lower(), 0.5),
            "cctv_available": int(r.get("has_cctv", 0)),
            "has_guard": int(r.get("has_guard", 0)),
            "curfew_hour": str(r.get("curfew_hour", "")).strip(),
            "description": r.get("notes", ""),
            "source": "bit_mesra_micro_zone",
        })
    return out


@api_router.get("/zones")
def list_zones(device_id: Optional[str] = None, dataset: str = "all"):
    ranchi_zones = zone_index.list_zones(device_id=device_id)
    ds = (dataset or "all").lower()
    if ds == "ranchi" or device_id:
        zones = ranchi_zones
    elif ds == "campus":
        zones = _campus_rows_as_zones()
    else:
        zones = _campus_rows_as_zones() + ranchi_zones
    return {"count": len(zones), "zones": zones}


@api_router.post("/telemetry")
def receive_telemetry(payload: TelemetryIn):
    t0 = time.time()
    now = time.time()
    state = device_state.setdefault(payload.device_id, {
        "last_lat": payload.lat,
        "last_lng": payload.lng,
        "last_ts": now,
        "dwell_anchor_lat": payload.lat,
        "dwell_anchor_lng": payload.lng,
        "dwell_start_ts": now,
        "ema_risk": None,
        "unsafe_streak": 0,
        "last_status": "SAFE",
        "last_alert_ts": 0.0,
        "latest": None,
    })

    # 1. Per-device speed & dwell-time tracking
    dt = max(1.0, now - state["last_ts"])
    moved_m = haversine_m(state["last_lat"], state["last_lng"], payload.lat, payload.lng)
    speed_kmh = ((moved_m / dt) * 3.6) if (dt >= 2.0 and moved_m >= 15.0) else 0.0
    speed_kmh = min(speed_kmh, 120.0)

    anchor_dist = haversine_m(state["dwell_anchor_lat"], state["dwell_anchor_lng"], payload.lat, payload.lng)
    if anchor_dist <= 25.0:
        dwell_sec = min(now - state["dwell_start_ts"], 3600.0)
    else:
        state["dwell_anchor_lat"] = payload.lat
        state["dwell_anchor_lng"] = payload.lng
        state["dwell_start_ts"] = now
        dwell_sec = 0.0

    # 2. Time + Live Open-Meteo Sunset & Weather Context
    ist_now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    ist_hour = payload.simulate_hour if payload.simulate_hour is not None else ist_now.hour
    is_weekend = 1 if ist_now.weekday() >= 5 else 0
    weather_ctx = get_live_weather_context(payload.lat, payload.lng, ist_hour)
    is_dark = (1 if (ist_hour >= 18 or ist_hour <= 5) else 0) if payload.simulate_hour is not None else weather_ctx["is_dark"]
    weather_hazard = weather_ctx["weather_hazard"]
    weather_label = weather_ctx["weather_label"]

    # 3. Spatial BallTree Geofence + KNN Spatial Inference (<2ms)
    geo = zone_index.query(payload.lat, payload.lng, payload.device_id)
    match_type = geo["match_type"]
    matched_zone = geo["matched_zone"]
    matched_label = geo["matched_label"]
    matched_dist = geo.get("matched_distance_m")
    nearby_cands = geo.get("nearby_candidates", [])

    # 4. Per-Device Schedule Check
    sched = check_device_schedule(payload.device_id, payload.lat, payload.lng, ist_hour)

    # 5. BIT Mesra Micro-Zone Campus Mode (138 polygons/places/roads + 19-feature Campus ML)
    use_campus = (
        campus_engine.enabled
        and CampusEngine.is_in_campus(payload.lat, payload.lng)
        and not (matched_zone and matched_zone.get("device_id") == payload.device_id)
    )

    if use_campus:
        campus_res = campus_engine.evaluate(payload.lat, payload.lng, ist_hour, is_weekend, is_dark, weather_label)
        zone_label = campus_res["zone"]
        matched_label = {"GREEN": 0, "YELLOW": 1, "RED": 2}[zone_label]
        risk_class = {"SAFE": 0, "CAUTION": 1, "UNSAFE": 2}[campus_res["status"]]
        raw_risk = campus_res["risk_score"]
        match_type = campus_res["match_type"]
        area_name = campus_res["area"]
        area_cat = campus_res["area_category"]
        crowd_score = campus_res["crowd_score"]
        lighting_score = campus_res["lighting_score"]
        reasons = list(campus_res["risk_reasons"])
        nearest_green = campus_res["nearest_green"]
        nearest_yellow = campus_res["nearest_yellow"]
        nearest_red = campus_res["nearest_red"]
        time_area_mismatch = 1 if (is_dark and matched_label == 2) else 0

        anomaly_detected = False
        if anomaly_model is not None and (speed_kmh > 0.0 or dwell_sec > 30.0):
            anom_feats = np.array([[
                speed_kmh, dwell_sec, geo["dist_to_safety_m"],
                geo["dist_to_red_m"], is_dark, crowd_score,
            ]], dtype=np.float32)
            if int(anomaly_model.predict(anom_feats)[0]) == -1:
                anomaly_detected = True

        if sched["mismatch"] == 1:
            risk_class = max(risk_class, 1)
            raw_risk = max(raw_risk, 0.55)
        if payload.fall_flag == 1:
            risk_class = 2
            raw_risk = max(raw_risk, 0.92)
    else:
        # 5b. Extract Ranchi Area Environment Features (Real OSM POI Density + Category Profile)
        if matched_zone:
            area_cat = matched_zone.get("area_category", "residential")
            pois_500m = int(matched_zone.get("nearby_pois_500m", 2))
            crowd_score = float(matched_zone.get("crowd_night", 0.25) if is_dark else matched_zone.get("crowd_day", 0.55))
            traffic_level = int(matched_zone.get("traffic_level", 1))
            lighting_score = float(matched_zone.get("lighting_score", 0.65))
            cctv = int(matched_zone.get("cctv_available", 0))
        else:
            area_cat = "outside"
            pois_500m = 0
            crowd_score = 0.15 if is_dark else 0.40
            traffic_level = 1
            lighting_score = 0.30 if is_dark else 0.60
            cctv = 0

        time_area_mismatch = 1 if (is_dark and area_cat in ("park", "water_edge", "forest")) else 0

        # 6. 16-Feature Calibrated Risk ML Prediction (HistGradientBoosting)
        features = np.array([[
            geo["dist_to_safety_m"],
            geo["dist_to_red_m"],
            pois_500m,
            matched_label,
            crowd_score,
            traffic_level,
            lighting_score,
            cctv,
            ist_hour,
            is_dark,
            weather_hazard,
            time_area_mismatch,
            sched["mismatch"],
            sched["dist_m"],
            speed_kmh,
            dwell_sec,
        ]], dtype=np.float32)

        risk_probs = risk_model.predict_proba(features)[0]
        risk_class = int(np.argmax(risk_probs))
        raw_risk = float(risk_probs[2])

        # 7. Unsupervised IsolationForest Movement/Context Anomaly Check
        anomaly_detected = False
        if anomaly_model is not None and (speed_kmh > 0.0 or dwell_sec > 30.0):
            anom_feats = np.array([[
                speed_kmh, dwell_sec, geo["dist_to_safety_m"],
                geo["dist_to_red_m"], is_dark, crowd_score,
            ]], dtype=np.float32)
            if int(anomaly_model.predict(anom_feats)[0]) == -1:
                anomaly_detected = True

        # Hard safety overrides: Red Zone, Park-at-Night, or Fall -> UNSAFE
        if matched_label == 2 or time_area_mismatch == 1 or payload.fall_flag == 1:
            risk_class = 2
            raw_risk = max(raw_risk, 0.92)

        zone_label = ZONE_NAMES.get(matched_label, "OUTSIDE_ZONES")
        nearest_green = geo.get("nearest_green")
        nearest_yellow = geo.get("nearest_yellow")
        nearest_red = geo.get("nearest_red")

        if match_type == "EXACT_ZONE" and matched_zone:
            area_name = matched_zone["name"]
        elif match_type == "NEARBY_INFERRED" and matched_zone:
            area_name = f"Near {matched_zone['name']} ({int(matched_dist or 0)}m)"
        else:
            osm_addr = reverse_geocode_osm(payload.lat, payload.lng)
            area_name = osm_addr or "Unmapped Area"

        reasons = []
        if match_type == "EXACT_ZONE" and matched_zone:
            reasons.append(
                f"Inside {matched_zone['name']} ({int(matched_dist or 0)}m from center, radius {int(matched_zone['radius_m'])}m)"
            )
            reasons.append(f"Area profile: {matched_zone.get('description', area_cat)} (nearby POIs: {pois_500m})")
        elif match_type == "NEARBY_INFERRED" and nearby_cands:
            cand_str = ", ".join(
                f"{c['name']} ({int(c['distance_m'])}m, {ZONE_NAMES.get(c['label'], '?')})"
                for c in nearby_cands
            )
            reasons.append(f"Inferred {zone_label} from nearby zones: {cand_str}")
        else:
            reasons.append(f"Outside saved Ranchi zones (>1.5 km from pins); nearest safety hub is {int(geo['dist_to_safety_m'])}m away")

        day_str = "Dark/Night" if is_dark else "Daylight"
        reasons.append(f"{day_str} ({ist_hour:02d}:00 IST) | Weather: {weather_label} | Crowd={crowd_score:.2f}, Light={lighting_score:.2f}")

    # 8. Temporal EMA Smoothing (prevents border GPS flicker)
    prev_ema = state["ema_risk"]
    if payload.fall_flag == 1 or prev_ema is None:
        smoothed_risk = raw_risk
    else:
        smoothed_risk = 0.65 * raw_risk + 0.35 * prev_ema
    state["ema_risk"] = smoothed_risk

    if risk_class == 2 and matched_label != 2 and time_area_mismatch == 0 and payload.fall_flag == 0:
        state["unsafe_streak"] += 1
        if state["unsafe_streak"] < 2 and state["last_status"] == "SAFE":
            risk_class = 1  # Require 2 consecutive readings before jumping SAFE -> UNSAFE on border
    elif risk_class == 2:
        state["unsafe_streak"] += 1
    else:
        state["unsafe_streak"] = 0

    final_status = RISK_NAMES[risk_class]

    # 9. Explainable AI Dynamic Annotations (Movement / Anomaly / Schedule / Fall)
    if speed_kmh > 0 or dwell_sec > 30:
        reasons.append(f"Movement: speed={speed_kmh:.1f} km/h, dwell={int(dwell_sec)}s")
    if anomaly_detected:
        reasons.append("Anomaly ML (IsolationForest): Unusual speed/dwell pattern in this area")
    if sched["active"]:
        if sched["mismatch"] == 1:
            reasons.append(f"Schedule mismatch: expected at {sched['expected_place']} ({int(sched['dist_m'])}m away)")
        else:
            reasons.append(f"On schedule at {sched['expected_place']}")
    if payload.fall_flag == 1:
        reasons.append("Fall detected by motion sensor")

    zone_reason = reasons[0] if reasons else ""

    # 10. Debounced FCM Push Alert
    alert_triggered = False
    should_alert = (final_status == "UNSAFE") and (
        state["last_status"] != "UNSAFE" or (now - state["last_alert_ts"]) >= ALERT_COOLDOWN_SEC
    )
    if should_alert:
        if payload.fall_flag == 1:
            reason = f"Fall Detected at {area_name}"
        elif time_area_mismatch == 1:
            reason = f"Night Risk in {area_cat.title()} Area: {area_name}"
        elif sched["mismatch"] == 1:
            reason = f"Schedule Mismatch! Expected at {sched['expected_place']}, now at {area_name}"
        else:
            reason = f"Entered {zone_label} Area: {area_name}"

        firebase.send_fcm_alert(
            device_id=payload.device_id,
            title=f"UNSAFE ALERT ({payload.device_id})",
            body=reason,
            data={
                "device_id": payload.device_id,
                "status": final_status,
                "zone": zone_label,
                "area": area_name,
                "lat": payload.lat,
                "lng": payload.lng,
                "risk_score": round(smoothed_risk, 3),
            },
        )
        state["last_alert_ts"] = now
        alert_triggered = True

    record = {
        "device_id": payload.device_id,
        "lat": payload.lat,
        "lng": payload.lng,
        "status": final_status,
        "zone": zone_label,
        "match_type": match_type,
        "area": area_name,
        "area_category": area_cat,
        "zone_reason": zone_reason,
        "risk_reasons": reasons,
        "weather": weather_label,
        "is_dark": bool(is_dark),
        "speed_kmh": round(speed_kmh, 1),
        "dwell_sec": int(dwell_sec),
        "anomaly_detected": anomaly_detected,
        "crowd_score": round(crowd_score, 2),
        "lighting_score": round(lighting_score, 2),
        "schedule_mismatch": bool(sched["mismatch"]),
        "expected_place": sched["expected_place"],
        "nearest_green": nearest_green,
        "nearest_yellow": nearest_yellow,
        "nearest_red": nearest_red,
        "risk_score": round(smoothed_risk, 3),
        "buzzer": 1 if final_status == "UNSAFE" else 0,
        "source": "android_gps_ml",
        "gsr": payload.gsr,
        "activity": payload.activity or ("Falling" if payload.fall_flag else "Monitoring"),
        "alert_triggered": alert_triggered,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    state["last_lat"] = payload.lat
    state["last_lng"] = payload.lng
    state["last_ts"] = now
    state["last_status"] = final_status
    state["latest"] = record
    firestore_synced = firebase.log_telemetry(payload.device_id, record)

    res_out = {
        "status": final_status,
        "zone": zone_label,
        "match_type": match_type,
        "area": area_name,
        "area_category": area_cat,
        "zone_reason": zone_reason,
        "risk_reasons": reasons,
        "weather": weather_label,
        "is_dark": bool(is_dark),
        "speed_kmh": round(speed_kmh, 1),
        "dwell_sec": int(dwell_sec),
        "anomaly_detected": anomaly_detected,
        "schedule_mismatch": bool(sched["mismatch"]),
        "expected_place": sched["expected_place"],
        "nearest_green": nearest_green,
        "nearest_yellow": nearest_yellow,
        "nearest_red": nearest_red,
        "risk_score": round(smoothed_risk, 3),
        "buzzer": 1 if final_status == "UNSAFE" else 0,
        "firestore_synced": firestore_synced,
        "firestore_mode": firebase.mode,
        "firestore_path": f"devices/{payload.device_id}",
    }
    fs_tag = "fs=OK" if firestore_synced else "fs=OFFLINE"
    record_api_log(
        "POST /telemetry",
        payload.device_id,
        f"({payload.lat:.5f}, {payload.lng:.5f}) spd={speed_kmh:.1f}",
        f"{final_status} | {zone_label} | {area_name} | risk={round(smoothed_risk, 3)} | {fs_tag}",
        t0,
    )
    return res_out


@api_router.get("/logs")
def get_api_logs():
    connected = [
        {
            "Device ID": dev_id,
            "Status": st["latest"]["status"] if st.get("latest") else "UNKNOWN",
            "Area": st["latest"]["area"] if st.get("latest") else "-",
            "Last Seen": st["latest"]["timestamp"] if st.get("latest") else "-",
        }
        for dev_id, st in device_state.items()
    ]
    return {"total_requests": len(request_logs), "connected_devices": connected, "logs": list(request_logs)}


@api_router.get("/device/{device_id}/latest")
def get_device_latest(device_id: str):
    state = device_state.get(device_id)
    if not state or not state.get("latest"):
        raise HTTPException(status_code=404, detail=f"No telemetry received yet for {device_id}")
    return state["latest"]


app.include_router(api_router)
