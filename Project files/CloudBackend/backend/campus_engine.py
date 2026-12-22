"""
Dedicated BIT Mesra Campus Micro-Zone Engine:
  - True Point-in-Polygon lookup over 54 campus buildings/grounds (ray-casting)
  - Fast BallTree lookup over all 138 campus places + roads
  - Real-time canteen opening_hours check (8 campus eateries)
  - 19-Feature Calibrated HistGradientBoosting Campus Risk Prediction
  - Hostel Curfew Awareness (9 PM Girls Hostel, 10 PM Boys Hostel)
"""

import csv
import json
import math
import os
import re
from typing import Dict, List, Optional

import joblib
import numpy as np
from sklearn.neighbors import BallTree

EARTH_RADIUS_M = 6371000.0
CAMPUS_BOUNDS = (23.398, 23.434, 85.416, 85.460)  # (lat_min, lat_max, lng_min, lng_max)

LIGHT_MAP = {"dark": 0.1, "moderate": 0.5, "bright": 0.95}
CROWD_MAP = {"sunsan": 0.05, "low": 0.25, "medium": 0.55, "high": 0.90}
ZONE_NAMES = {0: "GREEN", 1: "YELLOW", 2: "RED"}
RISK_NAMES = {0: "SAFE", 1: "CAUTION", 2: "UNSAFE"}


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def point_in_ring(lat: float, lng: float, ring_lonlat: List[List[float]]) -> bool:
    inside = False
    n = len(ring_lonlat)
    j = n - 1
    for i in range(n):
        xi, yi = ring_lonlat[i][0], ring_lonlat[i][1]
        xj, yj = ring_lonlat[j][0], ring_lonlat[j][1]
        intersect = ((yi > lat) != (yj > lat)) and (
            lng < (xj - xi) * (lat - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersect:
            inside = not inside
        j = i
    return inside


def parse_hours_range(oh_str: str):
    m = re.search(r"(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})", oh_str or "")
    if not m:
        return None
    return int(m.group(1)), int(m.group(3))


class CampusEngine:
    def __init__(self, master_csv: str, polygons_geojson: str, model_path: str):
        self.rows: List[Dict] = []
        self.polygons: List[Dict] = []
        self.canteen_anchors = []
        self.tree: Optional[BallTree] = None
        self.green_tree: Optional[BallTree] = None
        self.yellow_tree: Optional[BallTree] = None
        self.green_idx: List[int] = []
        self.yellow_idx: List[int] = []
        self.model = None
        self.enabled = False

        if not (os.path.isfile(master_csv) and os.path.isfile(model_path)):
            return

        with open(master_csv, encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))

        for r in self.rows:
            rng_h = parse_hours_range(r.get("opening_hours", ""))
            if rng_h:
                self.canteen_anchors.append((float(r["lat"]), float(r["lng"]), rng_h[0], rng_h[1], r["name"]))

        if os.path.isfile(polygons_geojson):
            with open(polygons_geojson, encoding="utf-8") as f:
                gj = json.load(f)
            for ft in gj.get("features", []):
                pr = ft.get("properties", {})
                geom = ft.get("geometry", {})
                name = pr.get("name")
                if not name:
                    continue
                rings = []
                if geom.get("type") == "Polygon":
                    rings = [geom["coordinates"][0]]
                elif geom.get("type") == "MultiPolygon":
                    rings = [p[0] for p in geom["coordinates"]]
                if rings:
                    self.polygons.append({"name": name, "rings": rings})

        coords_rad = np.radians([[float(r["lat"]), float(r["lng"])] for r in self.rows])
        self.tree = BallTree(coords_rad, metric="haversine")
        self.green_idx = [i for i, r in enumerate(self.rows) if r["zone_day"] == "Green"]
        self.yellow_idx = [i for i, r in enumerate(self.rows) if r["zone_day"] == "Yellow" or r["zone_night"] == "Yellow"]
        if self.green_idx:
            self.green_tree = BallTree(coords_rad[self.green_idx], metric="haversine")
        if self.yellow_idx:
            self.yellow_tree = BallTree(coords_rad[self.yellow_idx], metric="haversine")

        self.model = joblib.load(model_path)
        self.enabled = True

    @staticmethod
    def is_in_campus(lat: float, lng: float) -> bool:
        lat_min, lat_max, lng_min, lng_max = CAMPUS_BOUNDS
        return lat_min <= lat <= lat_max and lng_min <= lng <= lng_max

    def _find_polygon_match(self, lat: float, lng: float) -> Optional[Dict]:
        for poly in self.polygons:
            if any(point_in_ring(lat, lng, ring) for ring in poly["rings"]):
                # Find matching row in self.rows
                pname = poly["name"].lower()
                for r in self.rows:
                    if r["name"].lower() == pname:
                        return r
        return None

    def _nearest_in_subset(self, tree: Optional[BallTree], indices: List[int], point: np.ndarray) -> Optional[Dict]:
        if tree is None or not indices:
            return None
        d_rad, t_idx = tree.query(point, k=1)
        r = self.rows[indices[int(t_idx[0][0])]]
        return {
            "name": r["name"],
            "distance_m": round(float(d_rad[0][0] * EARTH_RADIUS_M), 1),
            "lat": float(r["lat"]),
            "lng": float(r["lng"]),
        }

    def evaluate(self, lat: float, lng: float, ist_hour: int, is_weekend: int, is_dark: int, weather_label: str) -> Dict:
        point = np.radians([[lat, lng]])
        poly_row = self._find_polygon_match(lat, lng)

        dists_rad, idxs = self.tree.query(point, k=min(5, len(self.rows)))
        nearest_dist_m = float(dists_rad[0][0] * EARTH_RADIUS_M)
        nearest_row = self.rows[int(idxs[0][0])]

        if poly_row is not None:
            chosen = poly_row
            match_type = "CAMPUS_POLYGON"
            dist_used = 0.0
        else:
            chosen = nearest_row
            dist_used = nearest_dist_m
            rad = float(chosen["radius_m"])
            if nearest_dist_m <= rad:
                match_type = "CAMPUS_EXACT"
            elif nearest_dist_m <= 200.0:
                match_type = "CAMPUS_NEARBY"
            else:
                match_type = "CAMPUS_PERIMETER"

        is_night = 1 if (ist_hour >= 19 or ist_hour <= 5 or is_dark == 1) else 0
        is_class = 1 if (not is_weekend and 8 <= ist_hour < 17) else 0
        open_canteens = [
            cname for clat, clng, sh, eh, cname in self.canteen_anchors
            if sh <= ist_hour < eh and haversine_m(lat, lng, clat, clng) <= 250.0
        ]

        light_score = LIGHT_MAP.get(str(chosen["lighting"]).lower(), 0.5)
        c_day = CROWD_MAP.get(str(chosen["crowd_day"]).lower(), 0.5)
        c_night = CROWD_MAP.get(str(chosen["crowd_night"]).lower(), 0.2)
        kind = str(chosen["kind"])
        crowd = c_night if is_night else (c_day * (0.75 if is_weekend and kind == "academic" else 1.0))

        feats = np.array([[
            float(chosen["distance_to_nearest_building"]),
            float(chosen["distance_to_hostel"]),
            float(chosen["distance_to_health_centre"]),
            float(chosen["distance_to_river"]),
            float(chosen["distance_to_forest"]),
            int(chosen["building_density_150m"]),
            float(chosen["nearest_road_distance"]),
            float(chosen["road_length_m"]),
            int(chosen["road_connectivity"]),
            float(chosen["distance_to_campus_boundary"]),
            int(chosen["has_cctv"]),
            int(chosen["has_guard"]),
            light_score,
            crowd,
            ist_hour,
            is_night,
            is_weekend,
            is_class,
            len(open_canteens),
        ]], dtype=np.float32)

        probs = self.model.predict_proba(feats)[0]
        cls = int(np.argmax(probs))
        risk_score = float(probs[2])
        if cls == 1:
            risk_score = max(risk_score, 0.35 * float(probs[1]))

        zone_label = ZONE_NAMES[cls]
        status_label = RISK_NAMES[cls]

        area_name = chosen["name"] if dist_used <= 120.0 else f"Near {chosen['name']} ({int(dist_used)}m)"

        reasons = [
            f"BIT Mesra {match_type}: {chosen['name']} ({int(dist_used)}m, type={chosen['kind']})",
            f"Security: CCTV={'Yes' if int(chosen['has_cctv']) else 'No'}, Guard={'Yes' if int(chosen['has_guard']) else 'No'}, Light={chosen['lighting']}",
            f"Time ({ist_hour:02d}:00 IST, {'Night' if is_night else 'Day'}, {'Weekend' if is_weekend else 'Weekday'}) | Weather: {weather_label}",
        ]
        if open_canteens:
            reasons.append(f"Open eateries within 250m: {', '.join(open_canteens)}")
        curfew_h = str(chosen.get("curfew_hour", "")).strip()
        if curfew_h:
            ch = int(float(curfew_h))
            if ist_hour >= ch or ist_hour < 6:
                reasons.append(f"Hostel curfew active ({ch}:00 hrs gate rule)")
            else:
                reasons.append(f"Hostel curfew at {ch}:00 hrs")

        nearest_green = self._nearest_in_subset(self.green_tree, self.green_idx, point)
        nearest_yellow = self._nearest_in_subset(self.yellow_tree, self.yellow_idx, point)

        return {
            "status": status_label,
            "zone": zone_label,
            "match_type": match_type,
            "area": area_name,
            "area_category": f"campus_{chosen['kind']}",
            "zone_reason": reasons[0],
            "risk_reasons": reasons,
            "crowd_score": round(crowd, 2),
            "lighting_score": light_score,
            "risk_score": round(risk_score, 3),
            "nearest_green": nearest_green,
            "nearest_yellow": nearest_yellow,
            "nearest_red": None,
        }
