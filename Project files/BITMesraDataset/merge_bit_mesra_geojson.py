"""
Merge Overpass campus data (export.geojson) into bit_mesra_zones.csv,
computing true polygon centroids and radii for all BIT Mesra buildings,
hostels (1..13 + Research Scholar + Tanzania), grounds, canteens, and spots.

Filters out outer boundary polygons (Kanke, Angara, Campus outer way)
and preserves all existing Google Places rows without duplicates.
"""

import csv
import json
import math
import os
import re

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(SCRIPT_DIR, "bit_mesra_zones.csv")
GEOJSON_PATH = os.path.join(SCRIPT_DIR, "export.geojson")
CLEAN_POLYGONS_PATH = os.path.join(SCRIPT_DIR, "bit_mesra_polygons.geojson")

SKIP_NAMES = {"kanke", "angara", "birla institute of technology"}


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def normalize_name(name):
    s = re.sub(r"\b(bit|mesra|birla institute of technology|ranchi|jharkhand)\b", "", name.lower())
    return re.sub(r"[^a-z0-9]", "", s)


def geom_centroid_and_radius(geom):
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if not coords:
        return None

    pts = []
    if gtype == "Point":
        pts = [(coords[1], coords[0])]
    elif gtype == "LineString":
        pts = [(c[1], c[0]) for c in coords]
    elif gtype == "Polygon":
        ring = coords[0]
        pts = [(c[1], c[0]) for c in ring]
    elif gtype == "MultiPolygon":
        for poly in coords:
            pts.extend([(c[1], c[0]) for c in poly[0]])

    if not pts:
        return None

    clat = sum(p[0] for p in pts) / len(pts)
    clng = sum(p[1] for p in pts) / len(pts)
    max_r = max((haversine_m(clat, clng, p[0], p[1]) for p in pts), default=35.0)
    return clat, clng, max_r


def infer_defaults(name, props_str):
    text = f"{name} {props_str}".lower()
    if any(k in text for k in ("dispensary", "hospital", "clinic", "pharmacy", "police", "security", "main gate")):
        return "safety_hub", "Green", 1, 1, "high", "medium", "bright"
    if any(k in text for k in ("hostel", "hall of residence", "dormitory")):
        return "hostel", "Green", 1, 1, "high", "medium", "bright"
    if any(k in text for k in ("department", "university", "lecture hall", "library", "auditorium", "academic", "lab", "school", "institute", "research", "workshop", "engineering", "hotel management", "food engineering", "polytechnic", "bay", "manufacturing")):
        return "academic", "Green", 1, 1, "high", "low", "bright"
    if any(k in text for k in ("canteen", "dhaba", "rasoi", "hot 'n' cold", "pahan", "mess", "cafe", "restaurant", "atm", "bank", "shop", "market", "store", "xerox", "oc", "bakery")):
        return "commercial_hub", "Green", 1, 0, "high", "medium", "bright"
    if any(k in text for k in ("park", "playground", "stadium", "ground", "lawn", "sports", "badminton", "shooting", "rocket testing")):
        return "ground_park", "Yellow", 0, 0, "medium", "sunsan", "moderate"
    if any(k in text for k in ("river", "bridge", "dam", "forest", "jungle", "back gate")):
        return "isolated_perimeter", "Red", 0, 0, "low", "sunsan", "dark"
    if any(k in text for k in ("guest house", "quarter", "temple", "mandir", "club house", "transport", "shorbagh")):
        return "residential_campus", "Yellow", 0, 0, "medium", "low", "moderate"
    return "campus_spot", "Yellow", 0, 0, "medium", "low", "moderate"


def main():
    records = []
    if os.path.isfile(CSV_PATH):
        with open(CSV_PATH, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["lat"] = float(r["lat"])
                r["lng"] = float(r["lng"])
                r["radius_m"] = int(float(r["radius_m"]))
                records.append(r)

    print(f"Loaded {len(records)} existing Google/OSM rows from bit_mesra_zones.csv")

    with open(GEOJSON_PATH, encoding="utf-8") as f:
        gj = json.load(f)

    clean_polygon_features = []
    added = 0
    updated_poly = 0

    for ft in gj.get("features", []):
        props = ft.get("properties", {})
        geom = ft.get("geometry", {})
        name = (props.get("name") or "").strip()
        if not name or name.lower() in SKIP_NAMES:
            continue

        res = geom_centroid_and_radius(geom)
        if not res:
            continue
        clat, clng, raw_rad = res

        # Skip giant outer boundary polygons (> 250m radius)
        if raw_rad > 250.0 and geom.get("type") in ("Polygon", "MultiPolygon"):
            continue

        if geom.get("type") in ("Polygon", "MultiPolygon"):
            clean_polygon_features.append(ft)

        poly_rad = int(max(30, min(140, round(raw_rad + 15))))
        props_tags = [str(v) for k, v in props.items() if k in ("building", "amenity", "leisure", "highway") and v]
        tags_str = ", ".join(props_tags)
        norm = normalize_name(name)

        # Match against existing rows by proximity & normalized name
        matched = None
        for rec in records:
            dist = haversine_m(clat, clng, rec["lat"], rec["lng"])
            rec_norm = normalize_name(rec["name"])
            if dist < 55 and (norm == rec_norm or (norm and rec_norm and (norm in rec_norm or rec_norm in norm))):
                matched = rec
                break
            if dist < 20:
                matched = rec
                break

        if matched:
            if geom.get("type") in ("Polygon", "MultiPolygon"):
                matched["radius_m"] = poly_rad
                if "osm_polygon" not in matched["source"]:
                    matched["source"] = matched["source"] + "+osm_polygon"
                updated_poly += 1
            continue

        cat, zone, cctv, guard, c_day, c_night, light = infer_defaults(name, tags_str)
        records.append({
            "place_id": props.get("@id", f"overpass_{len(records) + 1}"),
            "name": name,
            "category": cat,
            "lat": round(clat, 6),
            "lng": round(clng, 6),
            "radius_m": poly_rad,
            "zone_suggestion": zone,
            "has_cctv": cctv,
            "has_guard": guard,
            "crowd_day": c_day,
            "crowd_night": c_night,
            "lighting": light,
            "google_types": tags_str or "osm_feature",
            "address": "BIT Mesra Campus, Jharkhand 835215",
            "source": "overpass_geojson",
            "notes": "",
        })
        added += 1

    records.sort(key=lambda r: (r["category"], r["name"].lower()))

    fieldnames = [
        "place_id", "name", "category", "lat", "lng", "radius_m",
        "zone_suggestion", "has_cctv", "has_guard", "crowd_day",
        "crowd_night", "lighting", "google_types", "address", "source", "notes",
    ]
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    with open(CLEAN_POLYGONS_PATH, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": clean_polygon_features}, f)

    hostels = sorted([r["name"] for r in records if r["category"] == "hostel" or "hostel" in r["name"].lower()])
    print(f"Added {added} new spots from export.geojson; updated {updated_poly} polygon radii.")
    print(f"Total merged BIT Mesra locations: {len(records)} -> {CSV_PATH}")
    print(f"Saved {len(clean_polygon_features)} clean building/ground polygons -> {CLEAN_POLYGONS_PATH}")
    print(f"Hostels in dataset ({len(hostels)}): {hostels}")


if __name__ == "__main__":
    main()
