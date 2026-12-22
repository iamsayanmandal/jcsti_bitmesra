"""
Collect all mapped places, hostels, gates, departments, grounds, roads,
and perimeter spots inside BIT Mesra Campus using:
  1. Google Places API (New): places:searchNearby + places:searchText
  2. OpenStreetMap Photon API (free companion coverage)

Leaves the main Ranchi dataset untouched and writes an editable
BIT Mesra dataset to: bit_mesra_zones.csv

Usage:
  GOOGLE_MAPS_API_KEY="your_key" python3 collect_bit_mesra.py
"""

import csv
import json
import math
import os
import re
import subprocess
import time
import urllib.parse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(SCRIPT_DIR, "bit_mesra_zones.csv")

# Strict BIT Mesra Campus + Immediate Perimeter Bounding Box
LAT_MIN, LAT_MAX = 23.395, 23.438
LNG_MIN, LNG_MAX = 85.415, 85.465
PHOTON_BBOX = f"{LNG_MIN},{LAT_MIN},{LNG_MAX},{LAT_MAX}"

# Overlapping grid circles across BIT Mesra (max 20 results per Google Nearby call)
GOOGLE_CIRCLES = [
    ("Campus Center / Academic", 23.4123, 85.4399, 650.0),
    ("Hostel Zone North-West", 23.4200, 85.4335, 650.0),
    ("Hostel Zone North-East", 23.4215, 85.4445, 650.0),
    ("Main Gate / Mesra West", 23.4180, 85.4255, 700.0),
    ("BIT Mesra Chowk / Quarters", 23.4275, 85.4250, 750.0),
    ("East Sports / River Edge", 23.4115, 85.4510, 750.0),
    ("South Campus / R&D / Workshops", 23.4045, 85.4355, 750.0),
]

GOOGLE_TEXT_QUERIES = [
    "Hostel Birla Institute of Technology Mesra",
    "Hostel 1 Hostel 2 Hostel 5 Hostel 6 BIT Mesra",
    "Hostel 9 Hostel 10 Hostel 13 BIT Mesra",
    "Girls Hostel PG Hostel BIT Mesra",
    "Department BIT Mesra Ranchi",
    "Main Gate BIT Mesra Ranchi",
    "Gate Canteen Library Auditorium BIT Mesra",
    "Dispensary Hospital Security BIT Mesra",
    "ATM Bank Guest House IC Arena BIT Mesra",
    "Ground Stadium Park Temple Quarters BIT Mesra",
    "Subarnarekha River Bridge Mesra Ranchi",
]

OSM_PHOTON_QUERIES = [
    "BIT Mesra",
    "Hostel BIT Mesra",
    "Mesra Ranchi",
    "BIT Playground",
    "Birla Institute of Technology",
]


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def normalize_name(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def in_mesra_bbox(lat, lng):
    return LAT_MIN <= lat <= LAT_MAX and LNG_MIN <= lng <= LNG_MAX


def google_post(endpoint, payload, api_key):
    url = f"https://places.googleapis.com/v1/{endpoint}"
    res = subprocess.run(
        [
            "curl", "-sS", "--fail", "--max-time", "20",
            "-X", "POST", url,
            "-H", "Content-Type: application/json",
            "-H", f"X-Goog-Api-Key: {api_key}",
            "-H", "X-Goog-FieldMask: places.id,places.displayName,places.location,places.types,places.formattedAddress",
            "-d", json.dumps(payload),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def fetch_photon(query, limit=30):
    params = urllib.parse.urlencode({
        "q": query,
        "lat": 23.415,
        "lon": 85.439,
        "bbox": PHOTON_BBOX,
        "limit": limit,
    })
    res = subprocess.run(
        ["curl", "-sS", "--fail", "--max-time", "20", f"https://photon.komoot.io/api/?{params}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def infer_defaults(name, types_str):
    text = f"{name} {types_str}".lower()
    if any(k in text for k in ("hospital", "clinic", "dispensary", "pharmacy", "police", "security", "main gate", "fire")):
        return "safety_hub", 50, "Green", 1, 1, "high", "medium", "bright"
    if any(k in text for k in ("hostel", "hall of residence", "dormitory")):
        return "hostel", 60, "Green", 1, 1, "high", "medium", "bright"
    if any(k in text for k in ("department", "university", "college", "library", "auditorium", "lecture", "academic", "lab", "school", "institute", "r&d", "workshop")):
        return "academic", 65, "Green", 1, 1, "high", "low", "bright"
    if any(k in text for k in ("canteen", "mess", "cafe", "restaurant", "atm", "bank", "shop", "market", "store", "chowk", "bakery")):
        return "commercial_hub", 55, "Green", 1, 0, "high", "medium", "bright"
    if any(k in text for k in ("park", "playground", "stadium", "ground", "sports", "complex", "field", "garden", "tennis", "basketball")):
        return "ground_park", 80, "Yellow", 0, 0, "medium", "sunsan", "moderate"
    if any(k in text for k in ("river", "bridge", "dam", "forest", "jungle", "back gate", "ring road", "highway")):
        return "isolated_perimeter", 90, "Red", 0, 0, "low", "sunsan", "dark"
    if any(k in text for k in ("quarter", "residence", "housing", "temple", "mandir", "guest house", "parking")):
        return "residential_campus", 60, "Yellow", 0, 0, "medium", "low", "moderate"
    return "campus_spot", 60, "Yellow", 0, 0, "medium", "low", "moderate"


def main():
    api_key = os.environ.get("GOOGLE_MAPS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set GOOGLE_MAPS_API_KEY environment variable before running.")

    places_by_id = {}
    all_records = []

    def add_record(place_id, name, lat, lng, types_list, address, source):
        if not in_mesra_bbox(lat, lng):
            return False
        if place_id and place_id in places_by_id:
            return False

        norm = normalize_name(name)
        for existing in all_records:
            dist = haversine_m(lat, lng, existing["lat"], existing["lng"])
            if dist < 20 or (dist < 45 and normalize_name(existing["name"]) == norm):
                return False

        types_str = ", ".join(types_list)
        cat, rad, zone, cctv, guard, c_day, c_night, light = infer_defaults(name, types_str)
        rec = {
            "place_id": place_id or f"osm_{len(all_records) + 1}",
            "name": name.strip(),
            "category": cat,
            "lat": round(float(lat), 6),
            "lng": round(float(lng), 6),
            "radius_m": rad,
            "zone_suggestion": zone,
            "has_cctv": cctv,
            "has_guard": guard,
            "crowd_day": c_day,
            "crowd_night": c_night,
            "lighting": light,
            "google_types": types_str,
            "address": address,
            "source": source,
            "notes": "",
        }
        if place_id:
            places_by_id[place_id] = rec
        all_records.append(rec)
        return True

    # 1. Google Places Nearby Search across 7 campus circles
    print("[1/3] Querying Google Places Nearby Search across BIT Mesra grid...")
    for label, clat, clng, crad in GOOGLE_CIRCLES:
        try:
            resp = google_post(
                "places:searchNearby",
                {
                    "maxResultCount": 20,
                    "locationRestriction": {
                        "circle": {"center": {"latitude": clat, "longitude": clng}, "radius": crad}
                    },
                },
                api_key,
            )
            added = 0
            for p in resp.get("places", []):
                loc = p.get("location", {})
                name = p.get("displayName", {}).get("text", "")
                if not name or "latitude" not in loc:
                    continue
                if add_record(
                    p.get("id"), name, loc["latitude"], loc["longitude"],
                    p.get("types", []), p.get("formattedAddress", ""), "google_nearby"
                ):
                    added += 1
            print(f"  {label}: +{added} places (total: {len(all_records)})")
        except Exception as exc:
            print(f"  {label} failed: {exc}")

    # 2. Google Places Text Search for hostels, departments, gates, grounds, etc.
    print("\n[2/3] Querying Google Places Text Search for BIT Mesra spots...")
    for q in GOOGLE_TEXT_QUERIES:
        try:
            resp = google_post(
                "places:searchText",
                {
                    "textQuery": q,
                    "maxResultCount": 20,
                    "locationBias": {
                        "circle": {"center": {"latitude": 23.415, "longitude": 85.439}, "radius": 2500.0}
                    },
                },
                api_key,
            )
            added = 0
            for p in resp.get("places", []):
                loc = p.get("location", {})
                name = p.get("displayName", {}).get("text", "")
                if not name or "latitude" not in loc:
                    continue
                if add_record(
                    p.get("id"), name, loc["latitude"], loc["longitude"],
                    p.get("types", []), p.get("formattedAddress", ""), "google_text"
                ):
                    added += 1
            print(f"  '{q}': +{added} places (total: {len(all_records)})")
        except Exception as exc:
            print(f"  '{q}' failed: {exc}")

    # 3. OpenStreetMap Photon backup for extra campus hostels/buildings
    print("\n[3/3] Supplementing with OpenStreetMap Photon inside BIT Mesra...")
    for q in OSM_PHOTON_QUERIES:
        try:
            data = fetch_photon(q, limit=30)
            added = 0
            for feat in data.get("features", []):
                coords = feat.get("geometry", {}).get("coordinates", [])
                props = feat.get("properties", {})
                if len(coords) != 2:
                    continue
                lng, lat = float(coords[0]), float(coords[1])
                name = props.get("name") or ""
                if not name:
                    continue
                osm_types = [t for t in [props.get("osm_key"), props.get("osm_value")] if t]
                if add_record(None, name, lat, lng, osm_types, props.get("street", ""), "osm_photon"):
                    added += 1
            print(f"  OSM '{q}': +{added} places (total: {len(all_records)})")
        except Exception as exc:
            print(f"  OSM '{q}' skipped: {exc}")
        time.sleep(0.2)

    all_records.sort(key=lambda r: (r["category"], r["name"].lower()))

    fieldnames = [
        "place_id", "name", "category", "lat", "lng", "radius_m",
        "zone_suggestion", "has_cctv", "has_guard", "crowd_day",
        "crowd_night", "lighting", "google_types", "address", "source", "notes",
    ]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    print(f"\nSaved {len(all_records)} BIT Mesra locations to: {OUT_CSV}")


if __name__ == "__main__":
    main()
