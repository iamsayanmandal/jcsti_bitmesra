"""
VitalGuard-AI Cloud Backend (FastAPI + Multi-Model ML + BallTree + Firebase FCM)
Designed for 10+ concurrent ESP32-S3 devices and Hugging Face Spaces deployment.
"""

import math
import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import joblib
import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.firebase_service import FirebaseService
from backend.geofence import ZoneIndex

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ML_DIR = os.path.join(BASE_DIR, "ml_models")
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

RANCHI_CSV = os.environ.get(
    "RANCHI_AREAS_CSV",
    os.path.abspath(os.path.join(BASE_DIR, "..", "RanchiZoneDataset", "ranchi_areas.csv")),
)
# Fallback to local data/ranchi_areas.csv inside Docker container
if not os.path.isfile(RANCHI_CSV):
    RANCHI_CSV = os.path.join(DATA_DIR, "ranchi_areas.csv")

NLP_MODEL_PATH = os.path.join(ML_DIR, "cloud_nlp_pipeline.pkl")
RISK_MODEL_PATH = os.path.join(ML_DIR, "risk_rf_model.pkl")

ZONE_NAMES = {0: "GREEN", 1: "YELLOW", 2: "RED"}
RISK_NAMES = {0: "SAFE", 1: "CAUTION", 2: "UNSAFE"}
ALERT_COOLDOWN_SEC = 60

app = FastAPI(
    title="VitalGuard-AI Cloud ML API",
    description="Scalable Multi-Device Geofencing + NLP + Risk ML + FCM Backend",
    version="1.0.0",
)
api_router = APIRouter()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global singletons loaded once at startup
nlp_model = joblib.load(NLP_MODEL_PATH)
risk_model = joblib.load(RISK_MODEL_PATH)
firebase = FirebaseService(local_store_path=os.path.join(DATA_DIR, "local_store.json"))
zone_index = ZoneIndex()

# Per-device isolated state for 10+ concurrent hardware units
device_state: Dict[str, Dict] = {}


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


class ZoneCreateIn(BaseModel):
    device_id: Optional[str] = Field(default=None, example="VG_001")
    name: str = Field(..., example="School Gate Area")
    lat: float = Field(..., ge=-90.0, le=90.0, example=23.417569)
    lng: float = Field(..., ge=-180.0, le=180.0, example=85.439409)
    radius_m: float = Field(default=250.0, ge=20.0, le=5000.0)
    description: str = Field(..., example="crowded school gate with security guard and cctv")
    force_zone: Optional[str] = Field(default=None, description="Optional override: GREEN, YELLOW, RED")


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


# ---------------------- API Endpoints ----------------------
@api_router.get("/health")
def health():
    return {
        "status": "ok",
        "service": "VitalGuard-AI Cloud ML",
        "zones_loaded": len(zone_index.list_zones()),
        "active_devices": len(device_state),
        "firebase_connected": firebase.enabled,
    }


@api_router.post("/device/register-token")
def register_token(payload: TokenRegisterIn):
    firebase.register_fcm_token(payload.device_id, payload.fcm_token, payload.owner_name)
    return {"status": "registered", "device_id": payload.device_id}


@api_router.post("/zones")
def create_zone(payload: ZoneCreateIn):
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
        "nlp_confidence": round(nlp_conf, 3),
        "description": payload.description,
        "source": "parent_app",
    }

    firebase.save_custom_zone(zone_obj)
    zone_index.add_zone(zone_obj)

    return {"status": "saved", "zone": zone_obj}


@api_router.get("/zones")
def list_zones(device_id: Optional[str] = None):
    zones = zone_index.list_zones(device_id=device_id)
    return {"count": len(zones), "zones": zones}


@api_router.post("/telemetry")
def receive_telemetry(payload: TelemetryIn):
    now = time.time()
    state = device_state.setdefault(payload.device_id, {
        "last_lat": payload.lat,
        "last_lng": payload.lng,
        "last_ts": now,
        "dwell_start_ts": now,
        "gsr_history": [],
        "last_status": "SAFE",
        "last_alert_ts": 0.0,
        "latest": None,
    })

    # 1. Per-device speed & dwell-time computation
    dt = max(1.0, now - state["last_ts"])
    moved_m = haversine_m(state["last_lat"], state["last_lng"], payload.lat, payload.lng)
    speed_kmh = (moved_m / dt) * 3.6

    if moved_m < 25.0:
        dwell_sec = now - state["dwell_start_ts"]
    else:
        state["dwell_start_ts"] = now
        dwell_sec = 0.0

    # 2. Per-device GSR z-score
    gsr_hist: List[float] = state["gsr_history"]
    gsr_hist.append(payload.gsr)
    if len(gsr_hist) > 60:
        gsr_hist.pop(0)
    if len(gsr_hist) >= 5 and np.std(gsr_hist) > 1e-3:
        gsr_z = float((payload.gsr - np.mean(gsr_hist)) / np.std(gsr_hist))
    else:
        gsr_z = 0.0

    # 3. Spatial BallTree Geofence Lookup (<2ms)
    geo = zone_index.query(payload.lat, payload.lng, payload.device_id)
    matched_zone = geo["matched_zone"]
    matched_label = geo["matched_label"]

    # 4. Contextual Risk ML Prediction (RandomForest)
    utc_hour = datetime.now(timezone.utc).hour
    ist_hour = (utc_hour + 5) % 24
    is_night = 1 if (ist_hour >= 21 or ist_hour <= 5) else 0

    features = np.array([[
        geo["dist_to_safety_m"],
        geo["dist_to_red_m"],
        matched_label,
        ist_hour,
        is_night,
        min(speed_kmh, 120.0),
        min(dwell_sec, 3600.0),
        np.clip(gsr_z, -3.0, 5.0),
    ]], dtype=np.float32)

    risk_probs = risk_model.predict_proba(features)[0]
    risk_class = int(np.argmax(risk_probs))
    risk_score = float(risk_probs[2])  # Probability of UNSAFE

    # Hard safety overrides: Explicit Red Zone or Fall Flag -> UNSAFE
    if matched_label == 2 or payload.fall_flag == 1:
        risk_class = 2
        risk_score = max(risk_score, 0.95)

    final_status = RISK_NAMES[risk_class]
    zone_label = ZONE_NAMES.get(matched_label, "OUTSIDE_ZONES")
    area_name = matched_zone["name"] if matched_zone else "Unmapped Area"

    # 5. Debounced FCM Push Alert
    alert_triggered = False
    should_alert = (final_status == "UNSAFE") and (
        state["last_status"] != "UNSAFE" or (now - state["last_alert_ts"]) >= ALERT_COOLDOWN_SEC
    )
    if should_alert:
        reason = "Fall Detected" if payload.fall_flag == 1 else f"Entered {zone_label} Area: {area_name}"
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
                "risk_score": round(risk_score, 3),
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
        "area": area_name,
        "risk_score": round(risk_score, 3),
        "speed_kmh": round(speed_kmh, 2),
        "dwell_sec": int(dwell_sec),
        "gsr": payload.gsr,
        "activity": payload.activity or ("Falling" if payload.fall_flag else "Unknown"),
        "alert_triggered": alert_triggered,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    state["last_lat"] = payload.lat
    state["last_lng"] = payload.lng
    state["last_ts"] = now
    state["last_status"] = final_status
    state["latest"] = record

    firebase.log_telemetry(payload.device_id, record)

    return {
        "status": final_status,
        "zone": zone_label,
        "area": area_name,
        "risk_score": round(risk_score, 3),
        "buzzer": 1 if final_status == "UNSAFE" else 0,
    }


@api_router.get("/device/{device_id}/latest")
def get_device_latest(device_id: str):
    state = device_state.get(device_id)
    if not state or not state.get("latest"):
        raise HTTPException(status_code=404, detail=f"No telemetry received yet for {device_id}")
    return state["latest"]


app.include_router(api_router)
