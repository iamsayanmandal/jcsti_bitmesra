"""
Firebase Firestore + Firebase Cloud Messaging (FCM) integration.

Priority:
  1. Full Admin SDK (`firebase-admin`) when `FIREBASE_CREDENTIALS_JSON` or
     `serviceAccountKey.json` is configured (supports Firestore + FCM alerts).
  2. Automatic Firestore REST API v1 fallback (`rest_test_mode`) targeting
     `FIREBASE_PROJECT_ID` (default: `jcsti-bit`) so CloudBackend can write
     processed GPS/ML telemetry directly to Firestore while in Test Mode
     without needing extra secrets.
  3. Local JSON / console fallback whenever offline or unreachable.
"""

import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

try:
    import firebase_admin
    from firebase_admin import credentials, firestore, messaging
    FIREBASE_AVAILABLE = True
except ImportError:
    FIREBASE_AVAILABLE = False


def _clean_doc_id(raw_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", (raw_id or "VG_001").strip())
    return cleaned or "VG_001"


def _to_firestore_value(val: Any) -> Dict[str, Any]:
    """Convert a Python value into Firestore REST API v1 TypedValue JSON."""
    if val is None:
        return {"nullValue": None}
    if isinstance(val, bool):
        return {"booleanValue": val}
    if isinstance(val, int):
        return {"integerValue": str(val)}
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return {"doubleValue": 0.0}
        return {"doubleValue": float(val)}
    if isinstance(val, str):
        return {"stringValue": val}
    if isinstance(val, (list, tuple)):
        return {"arrayValue": {"values": [_to_firestore_value(v) for v in val]}}
    if isinstance(val, dict):
        return {
            "mapValue": {
                "fields": {str(k): _to_firestore_value(v) for k, v in val.items()}
            }
        }
    return {"stringValue": str(val)}


def _to_firestore_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"fields": {str(k): _to_firestore_value(v) for k, v in payload.items()}}


class FirebaseService:
    def __init__(self, local_store_path: str):
        self.local_store_path = local_store_path
        self.project_id = os.environ.get("FIREBASE_PROJECT_ID", "jcsti-bit").strip() or "jcsti-bit"
        self.rest_base = (
            f"https://firestore.googleapis.com/v1/projects/{self.project_id}/databases/(default)/documents"
        )
        self.db = None
        self.enabled = False
        self.mode = "local_only"
        self.last_sync_ok: Optional[bool] = None
        self.last_sync_at: Optional[str] = None
        self.last_error: Optional[str] = None
        self._init_firebase()
        self._local_data = self._load_local()

    def _init_firebase(self) -> None:
        if FIREBASE_AVAILABLE:
            cred_json = os.environ.get("FIREBASE_CREDENTIALS_JSON")
            cred_file = os.environ.get(
                "GOOGLE_APPLICATION_CREDENTIALS",
                os.path.join(os.path.dirname(self.local_store_path), "serviceAccountKey.json"),
            )
            try:
                if not firebase_admin._apps:
                    if cred_json:
                        cred = credentials.Certificate(json.loads(cred_json))
                        firebase_admin.initialize_app(cred)
                        self.db = firestore.client()
                        self.enabled = True
                        self.mode = "admin_sdk"
                        return
                    if os.path.isfile(cred_file):
                        cred = credentials.Certificate(cred_file)
                        firebase_admin.initialize_app(cred)
                        self.db = firestore.client()
                        self.enabled = True
                        self.mode = "admin_sdk"
                        return
                else:
                    self.db = firestore.client()
                    self.enabled = True
                    self.mode = "admin_sdk"
                    return
            except Exception as exc:
                self.last_error = f"Admin SDK init skipped ({exc})"
                print(f"[Firebase] {self.last_error}")

        # Test-mode Firestore REST API works automatically with project_id
        self.enabled = True
        self.mode = "rest_test_mode"

    def _load_local(self) -> Dict:
        if os.path.isfile(self.local_store_path):
            try:
                with open(self.local_store_path, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"tokens": {}, "custom_zones": [], "alerts": []}

    def _save_local(self) -> None:
        os.makedirs(os.path.dirname(self.local_store_path), exist_ok=True)
        with open(self.local_store_path, "w", encoding="utf-8") as f:
            json.dump(self._local_data, f, indent=2)

    def _rest_request(self, method: str, path: str, body: Dict[str, Any], update_fields: Optional[List[str]] = None) -> None:
        url = f"{self.rest_base}/{path.lstrip('/')}"
        if update_fields:
            qs = "&".join(f"updateMask.fieldPaths={urllib.parse.quote(fp)}" for fp in update_fields)
            url = f"{url}?{qs}"
        data = json.dumps(_to_firestore_fields(body)).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            resp.read()

    def _write_history_async(self, doc_id: str, subcollection: str, payload: Dict[str, Any]) -> None:
        def _worker() -> None:
            try:
                if self.mode == "admin_sdk" and self.db is not None:
                    self.db.collection("devices").document(doc_id).collection(subcollection).add(payload)
                elif self.mode == "rest_test_mode":
                    self._rest_request("POST", f"devices/{doc_id}/{subcollection}", payload)
            except Exception as exc:
                print(f"[Firestore {subcollection} Error] {doc_id}: {exc}")

        threading.Thread(target=_worker, daemon=True).start()

    def register_fcm_token(self, device_id: str, fcm_token: str, owner_name: str = "") -> None:
        self._local_data["tokens"][device_id] = fcm_token
        self._save_local()
        if self.mode == "admin_sdk" and self.db is not None:
            self.db.collection("devices").document(_clean_doc_id(device_id)).set({
                "device_id": device_id,
                "fcm_token": fcm_token,
                "owner_name": owner_name,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }, merge=True)

    def get_fcm_token(self, device_id: str) -> Optional[str]:
        if device_id in self._local_data["tokens"]:
            return self._local_data["tokens"][device_id]
        if self.mode == "admin_sdk" and self.db is not None:
            doc = self.db.collection("devices").document(_clean_doc_id(device_id)).get()
            if doc.exists:
                return doc.to_dict().get("fcm_token")
        return None

    def save_custom_zone(self, zone: Dict) -> None:
        self._local_data["custom_zones"].append(zone)
        self._save_local()
        if self.mode == "admin_sdk" and self.db is not None:
            self.db.collection("zones").document(zone["zone_id"]).set(zone)
        elif self.mode == "rest_test_mode":
            try:
                self._rest_request("PATCH", f"zones/{_clean_doc_id(zone['zone_id'])}", zone)
            except Exception as exc:
                print(f"[Firestore Zone Error] {exc}")

    def load_custom_zones(self) -> List[Dict]:
        if self.mode == "admin_sdk" and self.db is not None:
            docs = self.db.collection("zones").stream()
            return [d.to_dict() for d in docs]
        return list(self._local_data.get("custom_zones", []))

    def log_telemetry(self, device_id: str, record: Dict) -> bool:
        """
        Sync latest processed GPS/ML record to Firestore `devices/{device_id}`
        and append a trail entry to `devices/{device_id}/location_history`.
        Returns True when the primary live document write succeeds.
        """
        doc_id = _clean_doc_id(device_id)
        updated_ms = int(time.time() * 1000)
        doc_payload = {
            "device_id": device_id,
            "latest": record,
            "last_seen": record["timestamp"],
            "updated_at_ms": updated_ms,
        }

        try:
            if self.mode == "admin_sdk" and self.db is not None:
                self.db.collection("devices").document(doc_id).set(doc_payload, merge=True)
            elif self.mode == "rest_test_mode":
                self._rest_request(
                    "PATCH",
                    f"devices/{doc_id}",
                    doc_payload,
                    update_fields=["device_id", "latest", "last_seen", "updated_at_ms"],
                )
            else:
                return False

            self.last_sync_ok = True
            self.last_sync_at = record["timestamp"]
            self.last_error = None

            # Store lightweight history point in background so API response stays fast
            self._write_history_async(doc_id, "location_history", {**record, "updated_at_ms": updated_ms})
            if record.get("alert_triggered"):
                self._write_history_async(doc_id, "alerts", {
                    "device_id": device_id,
                    "status": record.get("status"),
                    "zone": record.get("zone"),
                    "area": record.get("area"),
                    "lat": record.get("lat"),
                    "lng": record.get("lng"),
                    "risk_score": record.get("risk_score"),
                    "zone_reason": record.get("zone_reason"),
                    "timestamp": record.get("timestamp"),
                    "updated_at_ms": updated_ms,
                })
            return True
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")[:220]
            self.last_sync_ok = False
            self.last_error = f"HTTP {exc.code}: {err_body}"
            print(f"[Firestore Sync Error] {doc_id}: {self.last_error}")
            return False
        except Exception as exc:
            self.last_sync_ok = False
            self.last_error = str(exc)[:220]
            print(f"[Firestore Sync Error] {doc_id}: {self.last_error}")
            return False

    def send_fcm_alert(self, device_id: str, title: str, body: str, data: Dict) -> bool:
        alert_entry = {
            "device_id": device_id,
            "title": title,
            "body": body,
            "data": data,
            "sent_at": datetime.now(timezone.utc).isoformat(),
        }
        self._local_data["alerts"].append(alert_entry)
        self._local_data["alerts"] = self._local_data["alerts"][-200:]
        self._save_local()

        token = self.get_fcm_token(device_id)
        if self.mode == "admin_sdk" and self.enabled and token:
            try:
                msg = messaging.Message(
                    notification=messaging.Notification(title=title, body=body),
                    data={k: str(v) for k, v in data.items()},
                    token=token,
                )
                messaging.send(msg)
                return True
            except Exception as exc:
                print(f"[FCM Error] {device_id}: {exc}")
                return False

        print(f"[ALERT -> {device_id}] {title} | {body}")
        return False
