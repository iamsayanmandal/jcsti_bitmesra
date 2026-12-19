"""
Expand Ranchi dataset to 300+ real, accurate OpenStreetMap locations using
both OSM Photon API (photon.komoot.io) and OSM Nominatim API, plus
free Open-Meteo Elevation API.

Outputs:
  - ranchi_areas_enriched.csv (300+ locations with 16 columns)
  - Copies directly to ../CloudBackend/data/ranchi_areas.csv
"""

import csv
import json
import math
import os
import shutil
import subprocess
import time
import urllib.parse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_CSV = os.path.join(SCRIPT_DIR, "ranchi_areas_enriched.csv")
OUT_CSV = os.path.join(SCRIPT_DIR, "ranchi_areas_enriched.csv")
CLOUD_CSV = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "CloudBackend", "data", "ranchi_areas.csv"))

# Greater Ranchi + BIT Mesra + Ring Road + Ormanjhi + Tupudana + Rukka Dam
LAT_MIN, LAT_MAX = 23.22, 23.52
LNG_MIN, LNG_MAX = 85.18, 85.56
PHOTON_BBOX = f"{LNG_MIN},{LAT_MIN},{LNG_MAX},{LAT_MAX}"
NOMINATIM_VIEWBOX = f"{LNG_MIN},{LAT_MAX},{LNG_MAX},{LAT_MIN}"

# Targeted OpenStreetMap queries across all Ranchi localities and risk types
OSM_QUERIES = [
    # Safety hubs (Green)
    ("police station Ranchi", "safety_hub"),
    ("hospital Ranchi", "safety_hub"),
    ("clinic medical center Ranchi", "safety_hub"),
    ("fire station Ranchi", "safety_hub"),
    ("Birsa Munda Airport Ranchi", "safety_hub"),
    # Campuses & Schools (Green)
    ("BIT Mesra Ranchi", "campus"),
    ("university college Ranchi", "campus"),
    ("school Ranchi", "campus"),
    ("hostel Ranchi", "campus"),
    ("Ranchi University", "campus"),
    # Busy Markets, Chowks & Transport (Green)
    ("chowk Ranchi", "market"),
    ("market Ranchi", "market"),
    ("mall Ranchi", "market"),
    ("supermarket Ranchi", "market"),
    ("railway station Ranchi", "market"),
    ("bus stand Ranchi", "market"),
    ("ATM Ranchi", "market"),
    ("petrol pump fuel Ranchi", "market"),
    ("Main Road Ranchi", "market"),
    ("Lalpur Ranchi", "market"),
    ("Ratu Road Ranchi", "market"),
    ("Kantatoli Ranchi", "market"),
    ("Upper Bazar Ranchi", "market"),
    # Parks & Residential (Yellow)
    ("park Ranchi", "park"),
    ("playground stadium Ranchi", "park"),
    ("Morabadi Ranchi", "park"),
    ("Doranda Ranchi", "residential"),
    ("Hinoo Ranchi", "residential"),
    ("Bariatu Ranchi", "residential"),
    ("Harmu Ranchi", "residential"),
    ("Argora Ranchi", "residential"),
    ("Ashok Nagar Ranchi", "residential"),
    ("Kadru Ranchi", "residential"),
    ("Kanke Road Ranchi", "residential"),
    ("Chutia Ranchi", "residential"),
    ("Piska More Ranchi", "residential"),
    ("Dipatoli Ranchi", "residential"),
    ("Namkum Ranchi", "residential"),
    ("Booty More Ranchi", "residential"),
    ("Khelgaon Ranchi", "residential"),
    # Highways, Dams, Forests, Industrial (Red)
    ("Ranchi Ring Road", "highway"),
    ("Ring Road Ranchi", "highway"),
    ("NH33 Ranchi", "highway"),
    ("NH 33 Ranchi", "highway"),
    ("NH20 Ranchi", "highway"),
    ("Tupudana Ranchi", "highway"),
    ("Ormanjhi Ranchi", "highway"),
    ("Pithoria Ranchi", "highway"),
    ("Kanke Dam Ranchi", "water_edge"),
    ("Dhurwa Dam Ranchi", "water_edge"),
    ("Hatia Dam Ranchi", "water_edge"),
    ("Rukka Dam Ranchi", "water_edge"),
    ("Subarnarekha river Ranchi", "water_edge"),
    ("forest Ranchi", "forest"),
    ("Birsa Zoo Ormanjhi", "forest"),
    ("Kokar Industrial Area Ranchi", "industrial"),
    ("Hatia Industrial Area Ranchi", "industrial"),
    ("Tatisilwai Ranchi", "industrial"),
    ("HEC Hatia Ranchi", "industrial"),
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
            "-A", "JCSTI-RanchiDataset/2.0 (educational-project)",
            url,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def fetch_photon(query, limit=25):
    params = urllib.parse.urlencode({
        "q": query,
        "lat": 23.37,
        "lon": 85.33,
        "bbox": PHOTON_BBOX,
        "limit": limit,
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
        name = props.get("name") or props.get("street") or props.get("district") or query.replace(" Ranchi", "")
        osm_tag = f"{props.get('osm_key', '')} {props.get('osm_value', '')} {props.get('type', '')}"
        results.append((name.strip(), lat, lng, osm_tag))
    return results


def fetch_nominatim(query, limit=20):
    params = urllib.parse.urlencode({
        "q": query,
        "format": "json",
        "limit": limit,
        "bounded": 1,
        "viewbox": NOMINATIM_VIEWBOX,
        "addressdetails": 0,
    })
    items = curl_json(f"https://nominatim.openstreetmap.org/search?{params}")
    results = []
    for item in items:
        lat, lng = float(item["lat"]), float(item["lon"])
        if not (LAT_MIN <= lat <= LAT_MAX and LNG_MIN <= lng <= LNG_MAX):
            continue
        name = (item.get("name") or item.get("display_name", "Ranchi Area").split(",")[0]).strip()
        osm_tag = f"{item.get('class', '')} {item.get('type', '')}"
        results.append((name, lat, lng, osm_tag))
    return results


def classify_osm_place(name, osm_tag, hint):
    text = f"{name} {osm_tag}".lower()
    if any(k in text for k in ("police", "hospital", "clinic", "medical", "fire_station", "airport", "pharmacy")):
        return "safety_hub", 0, 250
    if any(k in text for k in ("university", "college", "school", "institute", "campus", "hostel", "mesra", "academy", "vidyalaya", "xavier")):
        return "campus", 0, 350
    if any(k in text for k in ("market", "mall", "supermarket", "chowk", "station", "junction", "bus_station", "atm", "fuel", "bank", "bazar", "plaza")):
        return "market", 0, 300
    if any(k in text for k in ("dam", "reservoir", "lake", "river", "water", "ghat")):
        return "water_edge", 2, 400
    if any(k in text for k in ("forest", "wood", "jungle", "wildlife")):
        return "forest", 2, 450
    if any(k in text for k in ("ring road", "highway", "trunk", "motorway", "bypass", "nh33", "nh 33", "nh20")):
        return "highway", 2, 400
    if any(k in text for k in ("industrial", "factory", "hec", "tatisilwai", "kokar")):
        return "industrial", 2, 350
    if any(k in text for k in ("park", "playground", "stadium", "zoo", "garden", "ground")):
        return "park", 1, 250

    zone_map = {
        "safety_hub": 0, "campus": 0, "market": 0,
        "park": 1, "residential": 1,
        "highway": 2, "industrial": 2, "water_edge": 2, "forest": 2,
    }
    rad_map = {
        "safety_hub": 250, "campus": 350, "market": 300,
        "park": 250, "residential": 300,
        "highway": 400, "industrial": 350, "water_edge": 400, "forest": 450,
    }
    return hint, zone_map[hint], rad_map[hint]


def fetch_elevations_open_meteo(coords):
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
            print(f"Open-Meteo batch warning: {exc}")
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
    print(f"Starting with {len(records)} existing Ranchi locations...")

    def try_add(items, hint):
        added = 0
        for name, lat, lng, osm_tag in items:
            if any(haversine_m(lat, lng, slat, slng) < 120 for slat, slng in seen_coords):
                continue
            cat, zone_id, radius_m = classify_osm_place(name, osm_tag, hint)
            zone_name = {0: "Green", 1: "Yellow", 2: "Red"}[zone_id]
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
        return added

    # Pass 1: OSM Photon API (fast, accurate GeoJSON)
    print("\n[Pass 1] Querying OpenStreetMap Photon API...")
    for query, hint in OSM_QUERIES:
        try:
            items = fetch_photon(query, limit=25)
            added = try_add(items, hint)
            if added:
                print(f"  Photon '{query}' -> +{added} (total: {len(records)})")
        except Exception as exc:
            print(f"  Photon '{query}' skipped: {exc}")
        time.sleep(0.25)

    # Pass 2: OSM Nominatim API if we need more to cross 300+
    if len(records) < 320:
        print("\n[Pass 2] Querying OpenStreetMap Nominatim API for additional coverage...")
        for query, hint in OSM_QUERIES:
            if len(records) >= 340:
                break
            try:
                items = fetch_nominatim(query, limit=20)
                added = try_add(items, hint)
                if added:
                    print(f"  Nominatim '{query}' -> +{added} (total: {len(records)})")
            except Exception as exc:
                print(f"  Nominatim '{query}' skipped: {exc}")
            time.sleep(1.05)

    print(f"\nFetching elevation for {len(records)} coordinates via Open-Meteo...")
    elevations = fetch_elevations_open_meteo([(r["lat"], r["lng"]) for r in records])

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
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(enriched)

    shutil.copy2(OUT_CSV, CLOUD_CSV)

    counts = {0: 0, 1: 0, 2: 0}
    for r in enriched:
        counts[r["zone_id"]] += 1

    print(f"\nSaved {len(enriched)} accurate Ranchi OSM locations to:")
    print(f"  - {OUT_CSV}")
    print(f"  - {CLOUD_CSV}")
    print(f"Zone breakdown -> Green(0): {counts[0]}, Yellow(1): {counts[1]}, Red(2): {counts[2]}")


if __name__ == "__main__":
    main()
