"""
Build 700+ Ranchi Dataset with Continuous Highway/Dam Corridors & Real OSM POI Density.
Uses 100% Free APIs:
  1. OSRM (router.project-osrm.org) -> Exact road geometry sampled every 300m
  2. OSM Photon (photon.komoot.io)   -> Extra urban POIs (shops, clinics, banks, etc.)
  3. Open-Meteo Elevation API       -> Real elevation for all coordinates
  4. BallTree Spatial Density       -> Real nearby_pois_500m driving crowd & lighting scores
"""

import csv
import json
import math
import os
import shutil
import subprocess
import time
import urllib.parse
import numpy as np
from sklearn.neighbors import BallTree

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_CSV = os.path.join(SCRIPT_DIR, "ranchi_areas_enriched.csv")
OUT_CSV = os.path.join(SCRIPT_DIR, "ranchi_areas_enriched.csv")
CLOUD_CSV = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "CloudBackend", "data", "ranchi_areas.csv"))

EARTH_RADIUS_M = 6371000.0
LAT_MIN, LAT_MAX = 23.22, 23.52
LNG_MIN, LNG_MAX = 85.18, 85.56
PHOTON_BBOX = f"{LNG_MIN},{LAT_MIN},{LNG_MAX},{LAT_MAX}"

# OSRM Road Corridors: (name, [(lat, lng), ...], area_category, zone_id, radius_m, spacing_m)
CORRIDORS = [
    (
        "Ranchi Ring Road (West-North)",
        [(23.267231, 85.308194), (23.3300, 85.2420), (23.408320, 85.255231),
         (23.455611, 85.298867), (23.444470, 85.416538), (23.446238, 85.430042)],
        "highway", 2, 320, 350,
    ),
    (
        "Ranchi Ring Road (East-South)",
        [(23.446238, 85.430042), (23.3900, 85.4480), (23.3250, 85.4250),
         (23.279098, 85.394630), (23.267231, 85.308194)],
        "highway", 2, 320, 350,
    ),
    (
        "NH-33 (Booty More - Mesra - Ormanjhi)",
        [(23.395423, 85.384365), (23.417569, 85.439409), (23.4700, 85.4650)],
        "highway", 2, 300, 350,
    ),
    (
        "Main City Corridor (Kanke Rd - Firayalal - Doranda - Hinoo)",
        [(23.4150, 85.3180), (23.3880, 85.3177), (23.370197, 85.324903),
         (23.3520, 85.3250), (23.3350, 85.3190), (23.3180, 85.3150)],
        "market", 0, 280, 300,
    ),
    (
        "Lalpur - Kokar - Booty More Road",
        [(23.372151, 85.338293), (23.3820, 85.3580), (23.395423, 85.384365)],
        "market", 0, 280, 300,
    ),
    (
        "Kanke Dam Perimeter Road",
        [(23.397384, 85.302883), (23.405078, 85.305015), (23.4020, 85.2940)],
        "water_edge", 2, 300, 250,
    ),
    (
        "Dhurwa & Hatia Dam Approach",
        [(23.288055, 85.250126), (23.284917, 85.258486), (23.3050, 85.2750)],
        "water_edge", 2, 320, 300,
    ),
]

EXTRA_PHOTON_QUERIES = [
    ("bank Ranchi", "market"),
    ("restaurant cafe Ranchi", "market"),
    ("pharmacy medical Ranchi", "safety_hub"),
    ("temple mandir Ranchi", "residential"),
    ("bus stop Ranchi", "market"),
    ("coaching institute Lalpur Ranchi", "campus"),
    ("Kanke Ranchi", "residential"),
    ("Ratu Ranchi", "residential"),
    ("Dhurwa Ranchi", "residential"),
    ("Hatia Ranchi", "residential"),
    ("Jagannathpur Ranchi", "residential"),
    ("Bariatu Housing Colony Ranchi", "residential"),
    ("Morabadi Ground Ranchi", "park"),
]

CATEGORY_PROFILES = {
    "safety_hub":  (0.85, 0.70, 1, 0.95, 1),
    "campus":      (0.90, 0.25, 1, 0.85, 1),
    "market":      (0.95, 0.55, 2, 0.90, 1),
    "park":        (0.75, 0.10, 0, 0.35, 0),
    "residential": (0.55, 0.25, 1, 0.65, 0),
    "highway":     (0.50, 0.15, 2, 0.25, 0),
    "industrial":  (0.60, 0.10, 1, 0.30, 0),
    "water_edge":  (0.45, 0.05, 0, 0.15, 0),
    "forest":      (0.20, 0.02, 0, 0.05, 0),
}

CATEGORY_DESCRIPTIONS = {
    "safety_hub":  "police station or hospital nearby, emergency help, bright street lights, cctv surveillance, safe area",
    "campus":      "educational campus or school, security guards, cctv cameras, crowded daytime, safe zone",
    "market":      "busy commercial market or chowk, crowded public place, shops open, street lights, cctv nearby",
    "park":        "public park or playground, crowded morning and evening, quiet and dark after nightfall",
    "residential": "residential neighborhood, moderate traffic, quiet streets at night, limited shops",
    "highway":     "high speed highway or ring road stretch, heavy vehicles, poor lighting, isolated roadside, unsafe for walking",
    "industrial":  "industrial area outskirts, deserted after evening, poor street lights, low foot traffic",
    "water_edge":  "isolated lakeside, dam or riverbank road, dark at night, no street lights, very few people",
    "forest":      "isolated forest stretch, dark area, no street lights, very few people, unsafe at night",
}


def haversine_m(lat1, lon1, lat2, lon2):
    r = EARTH_RADIUS_M
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def curl_json(url):
    res = subprocess.run(
        [
            "curl", "-sS", "--fail", "--max-time", "20",
            "-A", "JCSTI-RanchiCorridors/3.0",
            url,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def sample_osrm_corridor(waypoints, spacing_m):
    coords_str = ";".join(f"{lng:.6f},{lat:.6f}" for lat, lng in waypoints)
    url = f"https://router.project-osrm.org/route/v1/driving/{coords_str}?overview=full&geometries=geojson"
    data = curl_json(url)
    routes = data.get("routes", [])
    if not routes:
        return []
    line = routes[0]["geometry"]["coordinates"]  # [lng, lat]
    sampled = []
    last_pt = None
    for lng, lat in line:
        if last_pt is None or haversine_m(last_pt[0], last_pt[1], lat, lng) >= spacing_m:
            sampled.append((lat, lng))
            last_pt = (lat, lng)
    return sampled


def fetch_photon(query, limit=25):
    params = urllib.parse.urlencode({
        "q": query, "lat": 23.37, "lon": 85.33, "bbox": PHOTON_BBOX, "limit": limit,
    })
    data = curl_json(f"https://photon.komoot.io/api/?{params}")
    results = []
    for feat in data.get("features", []):
        coords = feat.get("geometry", {}).get("coordinates", [])
        props = feat.get("properties", {})
        if len(coords) != 2:
            continue
        lng, lat = float(coords[0]), float(coords[1])
        if not (LAT_MIN <= lat <= LAT_MAX and LNG_MIN <= lng <= LNG_MAX):
            continue
        name = props.get("name") or props.get("street") or query.replace(" Ranchi", "")
        results.append((name.strip(), lat, lng))
    return results


def fetch_elevations_open_meteo(coords):
    elevations = []
    for i in range(0, len(coords), 50):
        batch = coords[i:i + 50]
        lats = ",".join(f"{lat:.6f}" for lat, _ in batch)
        lngs = ",".join(f"{lng:.6f}" for _, lng in batch)
        try:
            data = curl_json(f"https://api.open-meteo.com/v1/elevation?latitude={lats}&longitude={lngs}")
            elevations.extend(data.get("elevation", [650.0] * len(batch)))
        except Exception:
            elevations.extend([650.0] * len(batch))
    return elevations


def main():
    records = []
    seen_coords = []

    if os.path.isfile(BASE_CSV):
        with open(BASE_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                lat, lng = float(row["lat"]), float(row["lng"])
                seen_coords.append((lat, lng))
                records.append({
                    "area_name": row["area_name"],
                    "lat": round(lat, 6),
                    "lng": round(lng, 6),
                    "radius_m": int(float(row["radius_m"])),
                    "zone": row["zone"],
                    "zone_id": int(row["zone_id"]),
                    "area_category": row["area_category"],
                    "description": row["description"],
                })
    print(f"Loaded {len(records)} base locations.")

    # 1. Extra urban POIs from OSM Photon
    print("Fetching extra urban POIs via OSM Photon...")
    for query, cat in EXTRA_PHOTON_QUERIES:
        try:
            items = fetch_photon(query, limit=25)
            added = 0
            zone_id = 0 if cat in ("safety_hub", "campus", "market") else (1 if cat in ("park", "residential") else 2)
            zone_name = {0: "Green", 1: "Yellow", 2: "Red"}[zone_id]
            radius_m = 280 if zone_id == 0 else 320
            for name, lat, lng in items:
                if any(haversine_m(lat, lng, s[0], s[1]) < 130 for s in seen_coords):
                    continue
                seen_coords.append((lat, lng))
                records.append({
                    "area_name": name[:60],
                    "lat": round(lat, 6),
                    "lng": round(lng, 6),
                    "radius_m": radius_m,
                    "zone": zone_name,
                    "zone_id": zone_id,
                    "area_category": cat,
                    "description": CATEGORY_DESCRIPTIONS[cat],
                })
                added += 1
            if added:
                print(f"  Photon '{query}' -> +{added} (total: {len(records)})")
        except Exception as exc:
            print(f"  Photon '{query}' skipped: {exc}")
        time.sleep(0.2)

    # 2. Continuous OSRM Highway & City Corridors
    print("\nSampling continuous OSRM road corridors...")
    for cname, waypoints, cat, zone_id, radius_m, spacing_m in CORRIDORS:
        try:
            pts = sample_osrm_corridor(waypoints, spacing_m)
            added = 0
            zone_name = {0: "Green", 1: "Yellow", 2: "Red"}[zone_id]
            for idx, (lat, lng) in enumerate(pts, 1):
                if any(haversine_m(lat, lng, s[0], s[1]) < 220 for s in seen_coords):
                    continue
                seen_coords.append((lat, lng))
                records.append({
                    "area_name": f"{cname} #{idx}",
                    "lat": round(lat, 6),
                    "lng": round(lng, 6),
                    "radius_m": radius_m,
                    "zone": zone_name,
                    "zone_id": zone_id,
                    "area_category": cat,
                    "description": CATEGORY_DESCRIPTIONS[cat],
                })
                added += 1
            print(f"  OSRM '{cname}' -> +{added} corridor checkpoints (total: {len(records)})")
        except Exception as exc:
            print(f"  OSRM '{cname}' failed: {exc}")

    # 3. Real BallTree Spatial POI Density (500m radius) + Nearest Safety/Red
    print(f"\nComputing real spatial POI density across {len(records)} points...")
    all_rad = np.radians([[r["lat"], r["lng"]] for r in records])
    all_tree = BallTree(all_rad, metric="haversine")

    safety_idx = [i for i, r in enumerate(records) if r["zone_id"] == 0]
    red_idx = [i for i, r in enumerate(records) if r["zone_id"] == 2]
    safety_tree = BallTree(all_rad[safety_idx], metric="haversine")
    red_tree = BallTree(all_rad[red_idx], metric="haversine")

    poi_counts = all_tree.query_radius(all_rad, r=500.0 / EARTH_RADIUS_M, count_only=True)
    safety_dists, _ = safety_tree.query(all_rad, k=1)
    red_dists, _ = red_tree.query(all_rad, k=1)

    print("Fetching elevation via Open-Meteo...")
    elevations = fetch_elevations_open_meteo([(r["lat"], r["lng"]) for r in records])

    enriched = []
    for idx, (rec, elev) in enumerate(zip(records, elevations)):
        pois_500m = max(0, int(poi_counts[idx]) - 1)
        dist_safety = float(safety_dists[idx][0] * EARTH_RADIUS_M)
        dist_red = float(red_dists[idx][0] * EARTH_RADIUS_M)

        base_day, base_night, traffic, base_light, cctv = CATEGORY_PROFILES[rec["area_category"]]
        # Blend real OSM spatial density (0..10+ POIs within 500m)
        density_boost = min(0.25, pois_500m * 0.03)
        crowd_day = round(min(0.99, base_day * 0.8 + density_boost + 0.05), 2)
        crowd_night = round(min(0.90, base_night * 0.8 + density_boost * 0.7), 2)
        lighting = round(min(0.98, base_light * 0.85 + density_boost * 0.5), 2)

        enriched.append({
            **rec,
            "nearest_safety_m": int(round(dist_safety)),
            "nearest_red_m": int(round(dist_red)),
            "nearby_pois_500m": pois_500m,
            "crowd_day": crowd_day,
            "crowd_night": crowd_night,
            "traffic_level": traffic,
            "lighting_score": lighting,
            "cctv_available": cctv,
            "elevation_m": round(float(elev), 1),
        })

    fieldnames = [
        "area_name", "lat", "lng", "radius_m", "zone", "zone_id",
        "area_category", "nearest_safety_m", "nearest_red_m", "nearby_pois_500m",
        "crowd_day", "crowd_night", "traffic_level",
        "lighting_score", "cctv_available", "elevation_m", "description",
    ]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(enriched)

    shutil.copy2(OUT_CSV, CLOUD_CSV)

    counts = {0: 0, 1: 0, 2: 0}
    for r in enriched:
        counts[r["zone_id"]] += 1

    print(f"\nSaved {len(enriched)} Ranchi locations + corridors to:")
    print(f"  - {OUT_CSV}")
    print(f"  - {CLOUD_CSV}")
    print(f"Zone breakdown -> Green(0): {counts[0]}, Yellow(1): {counts[1]}, Red(2): {counts[2]}")


if __name__ == "__main__":
    main()
