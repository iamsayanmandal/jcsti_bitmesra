"""
Fast Spatial Geofencing Engine using scikit-learn BallTree (Haversine metric).
Supports thousands of zones with O(log N) lookup (<2 ms), prioritizes
Parent/Device-specific custom zones over global city zones, and returns
nearest Green, Yellow, and Red zones when outside registered areas.
"""

import csv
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
        self._yellow_tree: Optional[BallTree] = None
        self._red_tree: Optional[BallTree] = None
        self._safety_indices: List[int] = []
        self._yellow_indices: List[int] = []
        self._red_indices: List[int] = []

    @staticmethod
    def load_csv_zones(csv_path: str) -> List[Dict]:
        zones = []
        with open(csv_path, encoding="utf-8") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                zones.append({
                    "zone_id": f"ranchi_{idx}",
                    "device_id": None,
                    "name": row["area_name"],
                    "lat": float(row["lat"]),
                    "lng": float(row["lng"]),
                    "radius_m": float(row["radius_m"]),
                    "label": int(row["zone_id"]),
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
                self._yellow_tree = None
                self._red_tree = None
                return

            coords_rad = np.radians([[z["lat"], z["lng"]] for z in self._zones])
            self._all_tree = BallTree(coords_rad, metric="haversine")

            self._safety_indices = [i for i, z in enumerate(self._zones) if z["label"] == 0]
            self._yellow_indices = [i for i, z in enumerate(self._zones) if z["label"] == 1]
            self._red_indices = [i for i, z in enumerate(self._zones) if z["label"] == 2]

            self._safety_tree = (
                BallTree(coords_rad[self._safety_indices], metric="haversine")
                if self._safety_indices else None
            )
            self._yellow_tree = (
                BallTree(coords_rad[self._yellow_indices], metric="haversine")
                if self._yellow_indices else None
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

    def _nearest_from_tree(
        self,
        tree: Optional[BallTree],
        indices: List[int],
        point: np.ndarray,
        device_id: str,
    ) -> Optional[Dict]:
        if tree is None or not indices:
            return None
        k = min(10, len(indices))
        dists_rad, tree_idxs = tree.query(point, k=k)
        for d_r, t_idx in zip(dists_rad[0], tree_idxs[0]):
            z = self._zones[indices[int(t_idx)]]
            z_dev = z.get("device_id")
            if z_dev is not None and z_dev != device_id:
                continue
            return {
                "name": z["name"],
                "distance_m": round(float(d_r * EARTH_RADIUS_M), 1),
                "lat": z["lat"],
                "lng": z["lng"],
            }
        return None

    def query(self, lat: float, lng: float, device_id: str) -> Dict:
        """
        Return matched zone (prioritizing device-specific parent zones),
        plus nearest Green, Yellow, and Red zones.
        """
        with self._lock:
            if not self._zones or self._all_tree is None:
                return {
                    "matched_zone": None,
                    "matched_label": -1,
                    "dist_to_safety_m": 5000.0,
                    "dist_to_red_m": 5000.0,
                    "nearest_green": None,
                    "nearest_yellow": None,
                    "nearest_red": None,
                }

            point = np.radians([[lat, lng]])

            nearest_green = self._nearest_from_tree(self._safety_tree, self._safety_indices, point, device_id)
            nearest_yellow = self._nearest_from_tree(self._yellow_tree, self._yellow_indices, point, device_id)
            nearest_red = self._nearest_from_tree(self._red_tree, self._red_indices, point, device_id)

            dist_safety = nearest_green["distance_m"] if nearest_green else 5000.0
            dist_red = nearest_red["distance_m"] if nearest_red else 5000.0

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

            chosen = parent_match or global_match
            if chosen:
                return {
                    "matched_zone": chosen[1],
                    "matched_label": int(chosen[1]["label"]),
                    "matched_distance_m": round(chosen[0], 1),
                    "dist_to_safety_m": round(dist_safety, 1),
                    "dist_to_red_m": round(dist_red, 1),
                    "nearest_green": nearest_green,
                    "nearest_yellow": nearest_yellow,
                    "nearest_red": nearest_red,
                }

            return {
                "matched_zone": None,
                "matched_label": -1,
                "matched_distance_m": None,
                "dist_to_safety_m": round(dist_safety, 1),
                "dist_to_red_m": round(dist_red, 1),
                "nearest_green": nearest_green,
                "nearest_yellow": nearest_yellow,
                "nearest_red": nearest_red,
            }
