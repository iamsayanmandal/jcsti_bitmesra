"""
Fetch real coordinates and place metadata for Ranchi (including BIT Mesra,
Kanke, Lalpur, Hatia, Ring Road, etc.) from OpenStreetMap Nominatim API.

Outputs:
  1. ranchi_areas.csv     -> Real Ranchi coordinates for ESP32-S3 Flash geofencing
  2. zone_nlp_train.csv   -> Clean text + zone labels (0=Green, 1=Yellow, 2=Red)
                             for training the on-device TinyML NLP classifier.
"""

import csv
import json
import math
import os
import random
import subprocess
import time
import urllib.parse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
AREAS_CSV = os.path.join(SCRIPT_DIR, "ranchi_areas.csv")
NLP_TRAIN_CSV = os.path.join(SCRIPT_DIR, "zone_nlp_train.csv")

# Greater Ranchi bounding box: viewbox=west,north,east,south
VIEWBOX = "85.20,23.48,85.50,23.25"

# Queries covering diverse Green, Yellow, and Red zone locations across Ranchi
SEARCH_QUERIES = [
    # Safety / Green hubs
    ("police Ranchi", 15, "police"),
    ("hospital Ranchi", 15, "hospital"),
    ("university college Ranchi", 15, "campus"),
    ("BIT Mesra Ranchi", 5, "campus"),
    ("mall market Ranchi", 15, "market"),
    # Yellow / residential / parks
    ("park Ranchi", 12, "park"),
    ("residential colony Ranchi", 10, "residential"),
    # Red / highways / dams / forest / industrial outskirts
    ("Ring Road Ranchi", 10, "highway"),
    ("Kanke Dam Ranchi", 5, "water_edge"),
    ("Dhurwa Dam Ranchi", 5, "water_edge"),
    ("Hatia Industrial Area Ranchi", 6, "industrial"),
    ("Ormanjhi forest Ranchi", 6, "forest"),
    ("Tupudana Ranchi", 5, "highway"),
    ("Namkum Ranchi", 5, "suburb"),
    ("Booty More Ranchi", 5, "suburb"),
    ("Lalpur Chowk Ranchi", 5, "market"),
    ("Firayalal Chowk Ranchi", 5, "market"),
    ("Morabadi Ground Ranchi", 5, "park"),
]


def haversine_m(lat1, lon1, lat2, lon2):
    """Return distance in meters between two WGS84 coordinates."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def fetch_nominatim(query, limit=10):
    params = urllib.parse.urlencode({
        "q": query,
        "format": "json",
        "limit": limit,
        "bounded": 1,
        "viewbox": VIEWBOX,
        "addressdetails": 0,
    })
    url = f"https://nominatim.openstreetmap.org/search?{params}"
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


def classify_place(osm_class, osm_type, hint, nearest_safety_m):
    """
    Map OSM class/type + proximity to police/hospital into:
      (zone_name, zone_id, radius_m, description_without_proper_noun)
    """
    near_help = nearest_safety_m <= 1500

    if osm_type == "police" or hint == "police":
        return "Green", 0, 250, "police station nearby, active patrol, cctv surveillance, bright street lights, safe area"

    if osm_type in ("hospital", "clinic") or hint == "hospital":
        return "Green", 0, 250, "hospital medical center, security staff, emergency help nearby, well lit, busy road"

    if osm_type in ("university", "college", "school") or hint == "campus":
        return "Green", 0, 350, "educational campus, security guards, cctv cameras, crowded daytime, safe zone"

    if osm_type in ("marketplace", "mall", "supermarket") or osm_class == "shop" or hint == "market":
        return "Green", 0, 300, "busy commercial market, crowded public place, shops open, street lights, cctv nearby"

    if hint == "water_edge" or osm_class in ("natural", "waterway") and osm_type in ("water", "reservoir", "dam", "river"):
        desc = "isolated lakeside or dam road, dark at night, no street lights, very few people"
        if not near_help:
            desc += ", far from police help, unsafe stretch"
        return "Red", 2, 400, desc

    if hint == "forest" or osm_type in ("forest", "wood"):
        return "Red", 2, 450, "isolated forest road, dark area, no street lights, very few people, unsafe at night"

    if hint == "industrial" or osm_type == "industrial":
        return "Red", 2, 350, "industrial area outskirts, deserted after evening, poor street lights, low foot traffic"

    if hint == "highway" or osm_class == "highway" and osm_type in ("trunk", "primary", "motorway"):
        if near_help:
            return "Yellow", 1, 250, "busy main highway road, heavy traffic, street lights present, moderate pedestrian safety"
        return "Red", 2, 400, "high speed highway stretch, heavy vehicles, poor lighting, isolated roadside, unsafe for walking"

    if osm_type == "park" or hint == "park":
        return "Yellow", 1, 250, "public park area, crowded morning and evening, quiet and dark after nightfall"

    return "Yellow", 1, 300, "residential or suburban neighborhood, moderate traffic, quiet streets at night, limited shops"


def main():
    print("Fetching real Ranchi coordinates from OpenStreetMap Nominatim...")
    raw_results = []

    for query, limit, hint in SEARCH_QUERIES:
        try:
            items = fetch_nominatim(query, limit=limit)
            print(f"  '{query}' -> {len(items)} results")
            for item in items:
                item["_hint"] = hint
                raw_results.append(item)
        except Exception as exc:
            print(f"  '{query}' failed: {exc}")
        time.sleep(1.1)  # Respect Nominatim 1 req/sec policy

    # Collect police & hospital coordinates first for proximity calculation
    safety_points = []
    for item in raw_results:
        if item.get("type") in ("police", "hospital") or item.get("_hint") in ("police", "hospital"):
            safety_points.append((float(item["lat"]), float(item["lon"])))

    print(f"\nSafety reference points (police/hospitals): {len(safety_points)}")

    areas = []
    seen_coords = []

    for item in raw_results:
        lat = float(item["lat"])
        lon = float(item["lon"])

        # Deduplicate points within 180 meters
        if any(haversine_m(lat, lon, slat, slon) < 180 for slat, slon in seen_coords):
            continue

        nearest_safety = min(
            (haversine_m(lat, lon, slat, slon) for slat, slon in safety_points),
            default=9999.0,
        )

        zone_name, zone_id, radius_m, desc = classify_place(
            item.get("class", ""),
            item.get("type", ""),
            item.get("_hint", ""),
            nearest_safety,
        )

        name = item.get("name") or item.get("display_name", "Ranchi Area").split(",")[0].strip()

        seen_coords.append((lat, lon))
        areas.append({
            "area_name": name,
            "lat": round(lat, 6),
            "lng": round(lon, 6),
            "radius_m": radius_m,
            "zone": zone_name,
            "zone_id": zone_id,
            "nearest_safety_m": int(round(nearest_safety)),
            "description": desc,
        })

    with open(AREAS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "area_name", "lat", "lng", "radius_m",
                "zone", "zone_id", "nearest_safety_m", "description",
            ],
        )
        writer.writeheader()
        writer.writerows(areas)

    # Build balanced zone_nlp_train.csv (text + label only, no proper nouns)
    green_templates = [
        "crowded market with cctv cameras and police booth nearby",
        "university campus with security guards and bright street lights",
        "hospital area with emergency help and active traffic",
        "police station nearby, regular patrolling, safe public zone",
        "busy commercial street, shops open late, well lit road",
        "school zone with security staff and heavy daytime crowd",
        "shopping mall entrance, cctv surveillance, security guards",
        "main town square, bright lights, police booth, safe walking",
    ]
    yellow_templates = [
        "residential colony, quiet at night, moderate street lighting",
        "public park, busy in morning and evening, empty after dark",
        "semi busy main road, street lights present, moderate traffic",
        "neighborhood lane, few shops open, calm after 9 pm",
        "suburban street, moderate movement, limited police patrol",
        "college approach road, crowded in afternoon, quiet at night",
    ]
    red_templates = [
        "isolated highway stretch, no street lights, unsafe at night",
        "dark empty road near forest, very few people, crime risk",
        "deserted industrial area after evening, poor lighting, unsafe",
        "lonely lakeside or dam road, no cctv, far from police help",
        "high speed ring road, heavy trucks, dark roadside, dangerous",
        "snatching reported on isolated stretch, no lights, avoid alone",
        "riverbank edge with bushes, dark, no houses or security nearby",
        "empty bypass road at night, no street lights, emergency risk",
    ]

    nlp_rows = [(row["description"], row["zone_id"]) for row in areas]
    random.seed(42)
    for label_id, templates in [(0, green_templates), (1, yellow_templates), (2, red_templates)]:
        for _ in range(30):
            nlp_rows.append((random.choice(templates), label_id))

    random.shuffle(nlp_rows)

    with open(NLP_TRAIN_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["description", "label"])
        writer.writerows(nlp_rows)

    counts = {0: 0, 1: 0, 2: 0}
    for row in areas:
        counts[row["zone_id"]] += 1

    print(f"\nSaved {len(areas)} real Ranchi coordinates to: {AREAS_CSV}")
    print(f"Zone breakdown -> Green(0): {counts[0]}, Yellow(1): {counts[1]}, Red(2): {counts[2]}")
    print(f"Saved {len(nlp_rows)} NLP training rows to: {NLP_TRAIN_CSV}")


if __name__ == "__main__":
    main()
