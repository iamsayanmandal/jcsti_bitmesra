"""
Fast Spatial Geofencing Engine using scikit-learn BallTree (Haversine metric).
Supports thousands of zones with O(log N) lookup (<2 ms) and prioritizes
Parent/Device-specific custom zones over global city zones.
"""

import csv
import math
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.neighbors import BallTree

EARTH_RADIUS_M = 6371000.0


class ZoneIndex:
    def __init__(self):
        self._lock = threading.Lock()
        self._zones: List[Dict] = []
        self._all_tree: Optional[BallTree] = None
        self._safety_tree: Optional[BallTree] = None
        self._red_tree: Optional[BallTree] = None
        self._safety_indices: List[int] = []
        self._red_indices: List[int] = []

    @staticmethod
    def load_csv_zones(csv_path: str) -> List[Dict]:
        zones = []
        with open(csv_path, encoding="utf-8") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                zones.append({
                    "zone_id": f"ranchi_{idx}",
                    "device_id": None,  # Global zone
                    "name": row["area_name"],
                    "lat": float(row["lat"]),
                    "lng": float(row["lng"]),
                    "radius_m": float(row["radius_m"]),
                    "label": int(row["zone_id"]),  # 0=Green, 1=Yellow, 2=Red
                    "area_category": row.get("area_category", "residential"),
                    "crowd_day": float(row.get("crowd_day", 0.55)),
                    "crowd_night": float(row.get("crowd_night", 0.25)),
                    "traffic_level": int(float(row.get("traffic_level", 1))),
                    "lighting_score": float(row.get("lighting_score", 0.65)),
                    "cctv_available": int(float(row.get("cctv_available", 0))),
                    "elevation_m": float(row.get("elevation_m", 650.0)),
                    "description": row["description"],
                    "source": "ranchi_osm",
                })
        return zones

    def rebuild(self, zones: List[Dict]) -> None:
        with self._lock:
            self._zones = list(zones)
            if not self._zones:
                self._all_tree = None
                self._safety_tree = None
                self._red_tree = None
                return

            coords_rad = np.radians([[z["lat"], z["lng"]] for z in self._zones])
            self._all_tree = BallTree(coords_rad, metric="haversine")

            self._safety_indices = [i for i, z in enumerate(self._zones) if z["label"] == 0]
            self._red_indices = [i for i, z in enumerate(self._zones) if z["label"] == 2]

            self._safety_tree = (
                BallTree(coords_rad[self._safety_indices], metric="haversine")
                if self._safety_indices else None
            )
            self._red_tree = (
                BallTree(coords_rad[self._red_indices], metric="haversine")
                if self._red_indices else None
            )

    def add_zone(self, zone: Dict) -> None:
        with self._lock:
            updated = list(self._zones) + [zone]
        self.rebuild(updated)

    def list_zones(self, device_id: Optional[str] = None) -> List[Dict]:
        with self._lock:
            if device_id is None:
                return list(self._zones)
            return [z for z in self._zones if z.get("device_id") in (None, device_id)]

    def query(self, lat: float, lng: float, device_id: str) -> Dict:
        """
        Return matched zone (prioritizing device-specific parent zones),
        nearest safety (Green) distance, and nearest Red zone distance.
        """
        with self._lock:
            if not self._zones or self._all_tree is None:
                return {
                    "matched_zone": None,
                    "matched_label": -1,
                    "dist_to_safety_m": 5000.0,
                    "dist_to_red_m": 5000.0,
                }

            point = np.radians([[lat, lng]])

            # Distance to nearest Green/Safety point
            dist_safety = 5000.0
            if self._safety_tree is not None:
                d_rad, _ = self._safety_tree.query(point, k=1)
                dist_safety = float(d_rad[0][0] * EARTH_RADIUS_M)

            # Distance to nearest Red zone
            dist_red = 5000.0
            if self._red_tree is not None:
                d_rad, _ = self._red_tree.query(point, k=1)
                dist_red = float(d_rad[0][0] * EARTH_RADIUS_M)

            # Query top K nearest zones to find if inside radius
            k = min(10, len(self._zones))
            dists_rad, idxs = self._all_tree.query(point, k=k)

            parent_match: Optional[Tuple[float, Dict]] = None
            global_match: Optional[Tuple[float, Dict]] = None

            for d_r, idx in zip(dists_rad[0], idxs[0]):
                z = self._zones[int(idx)]
                z_dev = z.get("device_id")
                if z_dev is not None and z_dev != device_id:
                    continue
                dist_m = float(d_r * EARTH_RADIUS_M)
                if dist_m <= z["radius_m"]:
                    if z_dev == device_id:
                        if parent_match is None or dist_m < parent_match[0]:
                            parent_match = (dist_m, z)
                    elif global_match is None or dist_m < global_match[0]:
                        global_match = (dist_m, z)

            chosen = (parent_match or global_match)
            if chosen:
                return {
                    "matched_zone": chosen[1],
                    "matched_label": int(chosen[1]["label"]),
                    "matched_distance_m": round(chosen[0], 1),
                    "dist_to_safety_m": round(dist_safety, 1),
                    "dist_to_red_m": round(dist_red, 1),
                }

            return {
                "matched_zone": None,
                "matched_label": -1,
                "matched_distance_m": None,
                "dist_to_safety_m": round(dist_safety, 1),
                "dist_to_red_m": round(dist_red, 1),
            }
