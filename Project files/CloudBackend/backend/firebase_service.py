"""
Firebase Firestore + Firebase Cloud Messaging (FCM) integration.
Gracefully falls back to local JSON storage & console logging when
Firebase credentials are not yet configured.
"""

import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

try:
    import firebase_admin
    from firebase_admin import credentials, firestore, messaging
    FIREBASE_AVAILABLE = True
except ImportError:
    FIREBASE_AVAILABLE = False


class FirebaseService:
    def __init__(self, local_store_path: str):
        self.local_store_path = local_store_path
        self.db = None
        self.enabled = False
        self._init_firebase()
        self._local_data = self._load_local()

    def _init_firebase(self) -> None:
        if not FIREBASE_AVAILABLE:
            return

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
                elif os.path.isfile(cred_file):
                    cred = credentials.Certificate(cred_file)
                    firebase_admin.initialize_app(cred)
                else:
                    return
            self.db = firestore.client()
            self.enabled = True
        except Exception as exc:
            print(f"[Firebase] Running in local fallback mode ({exc})")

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

    def register_fcm_token(self, device_id: str, fcm_token: str, owner_name: str = "") -> None:
        self._local_data["tokens"][device_id] = fcm_token
        self._save_local()
        if self.enabled and self.db is not None:
            self.db.collection("devices").document(device_id).set({
                "device_id": device_id,
                "fcm_token": fcm_token,
                "owner_name": owner_name,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }, merge=True)

    def get_fcm_token(self, device_id: str) -> Optional[str]:
        if device_id in self._local_data["tokens"]:
            return self._local_data["tokens"][device_id]
        if self.enabled and self.db is not None:
            doc = self.db.collection("devices").document(device_id).get()
            if doc.exists:
                return doc.to_dict().get("fcm_token")
        return None

    def save_custom_zone(self, zone: Dict) -> None:
        self._local_data["custom_zones"].append(zone)
        self._save_local()
        if self.enabled and self.db is not None:
            self.db.collection("zones").document(zone["zone_id"]).set(zone)

    def load_custom_zones(self) -> List[Dict]:
        if self.enabled and self.db is not None:
            docs = self.db.collection("zones").stream()
            return [d.to_dict() for d in docs]
        return list(self._local_data.get("custom_zones", []))

    def log_telemetry(self, device_id: str, record: Dict) -> None:
        if self.enabled and self.db is not None:
            self.db.collection("devices").document(device_id).set({
                "latest": record,
                "last_seen": record["timestamp"],
            }, merge=True)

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
        if self.enabled and token:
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
