"""
100% Free Ranchi Dataset Builder & Enricher (No API Key / No Paid Billing Needed).
Uses:
  1. OpenStreetMap Nominatim API -> Expand real Ranchi coordinates & categories
  2. Open-Meteo Elevation API     -> Batch fetch real elevation (meters) for every coordinate
  3. Spatial + Contextual Rules   -> Compute nearest_safety_m, nearest_red_m,
                                     area_category, crowd_day, crowd_night,
                                     traffic_level, lighting_score, cctv_available

Later, when Google Maps API is approved, you can plug in live 'open_now'
and 'popular_times' into the exact same columns without changing the ML pipeline.
"""

import csv
import json
import math
import os
import subprocess
import time
import urllib.parse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_CSV = os.path.join(SCRIPT_DIR, "ranchi_areas.csv")
ENRICHED_CSV = os.path.join(SCRIPT_DIR, "ranchi_areas_enriched.csv")

VIEWBOX = "85.20,23.48,85.50,23.25"

# Additional Ranchi localities & POIs to expand coverage (100% free Nominatim)
EXTRA_QUERIES = [
    ("Doranda Ranchi", 4, "residential"),
    ("Hinoo Ranchi", 4, "market"),
    ("Bariatu Ranchi", 4, "residential"),
    ("Ratu Road Ranchi", 4, "market"),
    ("Harmu Ranchi", 4, "residential"),
    ("Kantatoli Ranchi", 4, "market"),
    ("Argora Ranchi", 4, "residential"),
    ("Kokar Ranchi", 4, "industrial"),
    ("Ranchi Junction", 4, "market"),
    ("Hatia Railway Station", 3, "market"),
    ("Birsa Munda Airport Ranchi", 3, "safety_hub"),
    ("Kanke Road Ranchi", 4, "residential"),
    ("Tatisilwai Ranchi", 4, "industrial"),
    ("Ormanjhi Ranchi", 4, "highway"),
    ("school Ranchi", 10, "campus"),
]

# Context profile by area_category:
# (crowd_day, crowd_night, traffic_level[0-2], lighting_score, cctv_available)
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


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def curl_json(url):
    res = subprocess.run(
        [
            "curl", "-sS", "--fail", "--max-time", "20",
            "-A", "VitalGuardAI-RanchiDataset/1.0 (educational-project)",
            url,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def fetch_nominatim(query, limit=5):
    params = urllib.parse.urlencode({
        "q": query,
        "format": "json",
        "limit": limit,
        "bounded": 1,
        "viewbox": VIEWBOX,
        "addressdetails": 0,
    })
    return curl_json(f"https://nominatim.openstreetmap.org/search?{params}")


def fetch_elevations_open_meteo(coords):
    """Batch-fetch elevation (m) for all coordinates using free Open-Meteo API."""
    elevations = []
    batch_size = 50
    for i in range(0, len(coords), batch_size):
        batch = coords[i:i + batch_size]
        lats = ",".join(f"{lat:.6f}" for lat, _ in batch)
        lngs = ",".join(f"{lng:.6f}" for _, lng in batch)
        url = f"https://api.open-meteo.com/v1/elevation?latitude={lats}&longitude={lngs}"
        try:
            data = curl_json(url)
            elevations.extend(data.get("elevation", [650.0] * len(batch)))
        except Exception as exc:
            print(f"Open-Meteo elevation batch warning: {exc}")
            elevations.extend([650.0] * len(batch))
    return elevations


def infer_category(name, desc, hint=""):
    text = f"{name} {desc} {hint}".lower()
    if any(k in text for k in ("police", "hospital", "medical", "airport")):
        return "safety_hub", 0, 250
    if any(k in text for k in ("university", "college", "school", "institute", "bit mesra", "campus")):
        return "campus", 0, 350
    if any(k in text for k in ("market", "chowk", "mall", "junction", "station", "commercial")):
        return "market", 0, 300
    if any(k in text for k in ("dam", "lake", "river", "water")):
        return "water_edge", 2, 400
    if any(k in text for k in ("forest", "wood")):
        return "forest", 2, 450
    if any(k in text for k in ("ring road", "highway", "bypass", "tupudana", "ormanjhi")):
        return "highway", 2, 400
    if any(k in text for k in ("industrial", "kokar", "tatisilwai")):
        return "industrial", 2, 350
    if any(k in text for k in ("park", "zoo", "ground")):
        return "park", 1, 250
    return "residential", 1, 300


def main():
    records = []
    seen_coords = []

    # 1. Load existing 38 Ranchi coordinates
    if os.path.isfile(BASE_CSV):
        with open(BASE_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                lat, lng = float(row["lat"]), float(row["lng"])
                cat, _, _ = infer_category(row["area_name"], row["description"])
                seen_coords.append((lat, lng))
                records.append({
                    "area_name": row["area_name"],
                    "lat": round(lat, 6),
                    "lng": round(lng, 6),
                    "radius_m": int(float(row["radius_m"])),
                    "zone": row["zone"],
                    "zone_id": int(row["zone_id"]),
                    "area_category": cat,
                    "description": row["description"],
                })
    print(f"Loaded {len(records)} existing Ranchi locations.")

    # 2. Fetch extra Ranchi localities from OpenStreetMap Nominatim
    print("Fetching additional Ranchi locations via OpenStreetMap Nominatim...")
    for query, limit, hint in EXTRA_QUERIES:
        try:
            items = fetch_nominatim(query, limit=limit)
            added = 0
            for item in items:
                lat, lng = float(item["lat"]), float(item["lon"])
                if any(haversine_m(lat, lng, slat, slng) < 180 for slat, slng in seen_coords):
                    continue
                name = (item.get("name") or item.get("display_name", "Ranchi Area").split(",")[0]).strip()
                cat, zone_id, radius_m = infer_category(name, item.get("type", ""), hint)
                zone_name = {0: "Green", 1: "Yellow", 2: "Red"}[zone_id]
                desc = f"{cat.replace('_', ' ')} area in ranchi"
                seen_coords.append((lat, lng))
                records.append({
                    "area_name": name,
                    "lat": round(lat, 6),
                    "lng": round(lng, 6),
                    "radius_m": radius_m,
                    "zone": zone_name,
                    "zone_id": zone_id,
                    "area_category": cat,
                    "description": desc,
                })
                added += 1
            print(f"  '{query}' -> +{added} new locations")
        except Exception as exc:
            print(f"  '{query}' skipped: {exc}")
        time.sleep(1.1)

    # 3. Fetch real elevation from Open-Meteo (100% free)
    print(f"\nFetching elevation for {len(records)} coordinates from Open-Meteo...")
    elevations = fetch_elevations_open_meteo([(r["lat"], r["lng"]) for r in records])

    # 4. Compute nearest safety & nearest red distances + environment profiles
    safety_pts = [(r["lat"], r["lng"]) for r in records if r["zone_id"] == 0]
    red_pts = [(r["lat"], r["lng"]) for r in records if r["zone_id"] == 2]

    enriched = []
    for rec, elev in zip(records, elevations):
        lat, lng = rec["lat"], rec["lng"]
        dist_safety = min((haversine_m(lat, lng, s[0], s[1]) for s in safety_pts), default=5000.0)
        dist_red = min((haversine_m(lat, lng, p[0], p[1]) for p in red_pts), default=5000.0)

        c_day, c_night, traffic, lighting, cctv = CATEGORY_PROFILES[rec["area_category"]]

        enriched.append({
            **rec,
            "nearest_safety_m": int(round(dist_safety)),
            "nearest_red_m": int(round(dist_red)),
            "crowd_day": c_day,
            "crowd_night": c_night,
            "traffic_level": traffic,
            "lighting_score": lighting,
            "cctv_available": cctv,
            "elevation_m": round(float(elev), 1),
        })

    fieldnames = [
        "area_name", "lat", "lng", "radius_m", "zone", "zone_id",
        "area_category", "nearest_safety_m", "nearest_red_m",
        "crowd_day", "crowd_night", "traffic_level",
        "lighting_score", "cctv_available", "elevation_m", "description",
    ]
    with open(ENRICHED_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(enriched)

    counts = {0: 0, 1: 0, 2: 0}
    for r in enriched:
        counts[r["zone_id"]] += 1

    print(f"\nSaved {len(enriched)} enriched Ranchi locations to: {ENRICHED_CSV}")
    print(f"Zone breakdown -> Green(0): {counts[0]}, Yellow(1): {counts[1]}, Red(2): {counts[2]}")


if __name__ == "__main__":
    main()
