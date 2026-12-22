"""
Unified BIT Mesra Campus Spatial ML Feature Extractor.
Combines:
  1. BIT_Mesra_Places.geojson (60 named places + 3 forest polygons + campus boundary + water tower)
  2. BIT_Mesra_Roads.geojson  (65 campus road segments, 20.96 km, surface & landmarks)
  3. bit_mesra_zones.csv      (Google Places safety/river/gate anchors missing in OSM)

Computes exact spatial & graph features for every Place and Road segment:
  - distance_to_nearest_building
  - distance_to_hostel
  - distance_to_health_centre
  - distance_to_river
  - distance_to_forest
  - building_density_150m
  - nearest_road_distance
  - road_length_m
  - road_connectivity
  - distance_to_campus_boundary

Outputs:
  - bit_mesra_master_features.csv (ready for ground-truth survey & Campus ML training)
"""

import csv
import json
import math
import os
import re

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PLACES_GJ = os.path.join(SCRIPT_DIR, "BIT_Mesra_Places.geojson")
ROADS_GJ = os.path.join(SCRIPT_DIR, "BIT_Mesra_Roads.geojson")
GOOGLE_CSV = os.path.join(SCRIPT_DIR, "bit_mesra_zones.csv")
OUT_MASTER_CSV = os.path.join(SCRIPT_DIR, "bit_mesra_master_features.csv")

EARTH_RADIUS_M = 6371000.0


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def point_to_segment_m(plat, plon, alat, alon, blat, blon):
    """Approximate planar projection distance (meters) from P to segment AB."""
    lat0 = math.radians(plat)
    m_per_deg_lat = 111132.92
    m_per_deg_lon = 111412.84 * math.cos(lat0)

    px, py = (plon - alon) * m_per_deg_lon, (plat - alat) * m_per_deg_lat
    bx, by = (blon - alon) * m_per_deg_lon, (blat - alat) * m_per_deg_lat

    len_sq = bx * bx + by * by
    if len_sq < 1e-9:
        return math.hypot(px, py)
    t = max(0.0, min(1.0, (px * bx + py * by) / len_sq))
    proj_x, proj_y = t * bx, t * by
    return math.hypot(px - proj_x, py - proj_y)


def point_to_polyline_m(plat, plon, coords_lonlat):
    if not coords_lonlat:
        return 9999.0
    if len(coords_lonlat) == 1:
        return haversine_m(plat, plon, coords_lonlat[0][1], coords_lonlat[0][0])
    best = 9999.0
    for i in range(len(coords_lonlat) - 1):
        a, b = coords_lonlat[i], coords_lonlat[i + 1]
        d = point_to_segment_m(plat, plon, a[1], a[0], b[1], b[0])
        if d < best:
            best = d
    return best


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
        pts = [(c[1], c[0]) for c in coords[0]]
    elif gtype == "MultiPolygon":
        for poly in coords:
            pts.extend([(c[1], c[0]) for c in poly[0]])
    if not pts:
        return None
    clat = sum(p[0] for p in pts) / len(pts)
    clng = sum(p[1] for p in pts) / len(pts)
    rad = max((haversine_m(clat, clng, p[0], p[1]) for p in pts), default=30.0)
    return clat, clng, rad


def polyline_midpoint(coords_lonlat):
    if not coords_lonlat:
        return None
    mid = coords_lonlat[len(coords_lonlat) // 2]
    return float(mid[1]), float(mid[0])


def norm_name(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def suggest_day_night_zones(layer, kind, highway, surface, d_boundary, d_forest, d_river, d_health):
    if layer == "road":
        if highway == "track" or surface == "unpaved":
            return "Yellow", "Red"
        if d_boundary < 45 or d_forest < 90 or d_river < 120:
            return "Yellow", "Red"
        if highway == "service":
            return "Green", "Yellow"
        return "Green", "Yellow"

    if kind in ("hostel", "safety_hub") or d_health < 40:
        return "Green", "Green"
    if kind in ("academic", "educational_institution", "government", "theatre", "bank", "atm", "bus_station"):
        return "Green", "Yellow"
    if kind in ("restaurant", "cafe", "food_court", "shop", "commercial_hub"):
        return "Green", "Green"
    if kind in ("park", "pitch", "sports_centre", "ground_park"):
        return "Green", "Red"
    if kind in ("wood", "isolated_perimeter"):
        return "Yellow", "Red"
    return "Yellow", "Yellow"


def main():
    with open(PLACES_GJ, encoding="utf-8") as f:
        places_feats = json.load(f).get("features", [])
    with open(ROADS_GJ, encoding="utf-8") as f:
        roads_feats = json.load(f).get("features", [])

    google_rows = []
    if os.path.isfile(GOOGLE_CSV):
        with open(GOOGLE_CSV, encoding="utf-8") as f:
            google_rows = list(csv.DictReader(f))

    # 1. Extract reference anchors
    buildings = []       # (lat, lng)
    hostels = []         # (lat, lng)
    health_pts = []      # (lat, lng)
    river_pts = []       # (lat, lng)
    forest_pts = []      # (lat, lng)
    boundary_ring = []   # [[lng, lat], ...]

    place_nodes = []
    seen_place_names = set()

    for ft in places_feats:
        pr = ft.get("properties", {})
        geom = ft.get("geometry", {})
        kind = pr.get("kind") or "other"
        layer = pr.get("layer") or "place"
        name = pr.get("name")

        lat = pr.get("lat")
        lng = pr.get("lng")
        poly_rad = 45.0

        res = geom_centroid_and_radius(geom)
        if res:
            clat, clng, r_m = res
            poly_rad = max(25.0, min(140.0, r_m + 10.0))
            if lat is None or lng is None:
                lat, lng = clat, clng

        if kind == "campus_boundary" and geom.get("type") == "Polygon":
            boundary_ring = geom["coordinates"][0]
            continue

        if lat is None or lng is None:
            continue
        lat, lng = float(lat), float(lng)

        if kind == "wood":
            forest_pts.append((lat, lng))
            name = name or f"Campus Forest Area #{len(forest_pts)}"

        if kind == "water_tower":
            name = name or "Campus Water Tower"

        if kind in ("academic", "educational_institution", "hostel", "restaurant",
                    "cafe", "food_court", "shop", "theatre", "guest_house",
                    "government", "arts_centre", "bank"):
            buildings.append((lat, lng))

        if kind == "hostel":
            hostels.append((lat, lng))

        if name:
            seen_place_names.add(norm_name(name))

        place_nodes.append({
            "node_id": pr.get("osm_id") or f"place_{len(place_nodes) + 1}",
            "layer": "forest" if kind == "wood" else "place",
            "name": name or f"Unnamed {kind}",
            "kind": kind,
            "highway": "",
            "surface": "",
            "lat": lat,
            "lng": lng,
            "radius_m": int(round(poly_rad)),
            "opening_hours": pr.get("opening_hours") or "",
            "notes_hint": pr.get("osm_url") or "",
        })

    # Pull critical Google Places anchors missing in OSM (Dispensary, Main Gate, Library, River/Boat)
    for gr in google_rows:
        gname = gr["name"].strip()
        glat, glng = float(gr["lat"]), float(gr["lng"])
        cat = gr["category"]
        lower = gname.lower()

        if any(k in lower for k in ("dispensary", "medical", "hospital", "clinic")):
            health_pts.append((glat, glng))
        if any(k in lower for k in ("boat", "river", "mini port")):
            river_pts.append((glat, glng))

        is_key_anchor = (
            any(k in lower for k in ("dispensary", "central library", "main gate", "boat facility", "mesra mini port", "bit route via boat"))
            or (cat == "safety_hub")
        )
        if is_key_anchor and norm_name(gname) not in seen_place_names:
            seen_place_names.add(norm_name(gname))
            if cat in ("academic", "safety_hub", "commercial_hub"):
                buildings.append((glat, glng))
            place_nodes.append({
                "node_id": gr["place_id"],
                "layer": "place_google",
                "name": gname,
                "kind": cat,
                "highway": "",
                "surface": "",
                "lat": glat,
                "lng": glng,
                "radius_m": int(float(gr["radius_m"])),
                "opening_hours": "",
                "notes_hint": "Added from Google Places (missing in OSM)",
            })

    # Fallback if no health/river found
    if not health_pts:
        health_pts.append((23.4123, 85.4399))
    if not river_pts:
        river_pts.append((23.40729, 85.43854))

    # 2. Parse Roads + Compute Road Connectivity
    road_geoms = []  # (osm_id, coords, props, start, end, mid)
    for ft in roads_feats:
        pr = ft.get("properties", {})
        coords = ft.get("geometry", {}).get("coordinates", [])
        if len(coords) < 2:
            continue
        start = (float(coords[0][1]), float(coords[0][0]))
        end = (float(coords[-1][1]), float(coords[-1][0]))
        mid = polyline_midpoint(coords)
        road_geoms.append((pr.get("osm_id"), coords, pr, start, end, mid))

    road_nodes = []
    for i, (oid, coords, pr, start, end, mid) in enumerate(road_geoms):
        # Connectivity = number of other road segments touching start or end within 25m
        conn = 0
        for j, (_, _, _, s2, e2, _) in enumerate(road_geoms):
            if i == j:
                continue
            if (
                min(haversine_m(start[0], start[1], s2[0], s2[1]),
                    haversine_m(start[0], start[1], e2[0], e2[1]),
                    haversine_m(end[0], end[1], s2[0], s2[1]),
                    haversine_m(end[0], end[1], e2[0], e2[1])) <= 25.0
            ):
                conn += 1

        near_lm = pr.get("near_midpoint") or "Campus Road"
        hw = pr.get("highway") or "road"
        surf = pr.get("surface") or "paved_or_unknown"
        rname = pr.get("name") or f"{hw.title()} near {near_lm} ({oid})"

        road_nodes.append({
            "node_id": oid,
            "layer": "road",
            "name": rname,
            "kind": hw,
            "highway": hw,
            "surface": surf,
            "lat": mid[0],
            "lng": mid[1],
            "radius_m": 30,
            "road_length_m": round(float(pr.get("length_m") or 0.0), 1),
            "road_connectivity": conn,
            "opening_hours": "",
            "notes_hint": pr.get("osm_url") or "",
        })

    # 3. Compute all 10 spatial features for every Place & Road node
    all_nodes = place_nodes + road_nodes
    output_rows = []

    for node in all_nodes:
        lat, lng = node["lat"], node["lng"]

        d_building = min((haversine_m(lat, lng, b[0], b[1]) for b in buildings), default=999.0)
        d_hostel = min((haversine_m(lat, lng, h[0], h[1]) for h in hostels), default=999.0)
        d_health = min((haversine_m(lat, lng, hp[0], hp[1]) for hp in health_pts), default=999.0)
        d_river = min((haversine_m(lat, lng, rp[0], rp[1]) for rp in river_pts), default=999.0)
        d_forest = min((haversine_m(lat, lng, fp[0], fp[1]) for fp in forest_pts), default=999.0)
        b_density = sum(1 for b in buildings if haversine_m(lat, lng, b[0], b[1]) <= 150.0)
        d_boundary = point_to_polyline_m(lat, lng, boundary_ring) if boundary_ring else 500.0

        # Nearest road distance & road features
        if node["layer"] == "road":
            d_road = 0.0
            r_len = node["road_length_m"]
            r_conn = node["road_connectivity"]
        else:
            best_road_d = 9999.0
            best_idx = 0
            for idx, (_, coords, _, _, _, _) in enumerate(road_geoms):
                d = point_to_polyline_m(lat, lng, coords)
                if d < best_road_d:
                    best_road_d = d
                    best_idx = idx
            d_road = best_road_d
            r_len = road_nodes[best_idx]["road_length_m"] if road_nodes else 0.0
            r_conn = road_nodes[best_idx]["road_connectivity"] if road_nodes else 0

        s_day, s_night = suggest_day_night_zones(
            node["layer"], node["kind"], node["highway"], node["surface"],
            d_boundary, d_forest, d_river, d_health
        )

        output_rows.append({
            "node_id": node["node_id"],
            "layer": node["layer"],
            "name": node["name"],
            "kind": node["kind"],
            "highway": node["highway"],
            "surface": node["surface"],
            "lat": round(lat, 6),
            "lng": round(lng, 6),
            "radius_m": node["radius_m"],
            "distance_to_nearest_building": round(d_building, 1),
            "distance_to_hostel": round(d_hostel, 1),
            "distance_to_health_centre": round(d_health, 1),
            "distance_to_river": round(d_river, 1),
            "distance_to_forest": round(d_forest, 1),
            "building_density_150m": b_density,
            "nearest_road_distance": round(d_road, 1),
            "road_length_m": r_len,
            "road_connectivity": r_conn,
            "distance_to_campus_boundary": round(d_boundary, 1),
            "opening_hours": node["opening_hours"],
            "suggested_zone_day": s_day,
            "suggested_zone_night": s_night,
            "has_cctv": "",
            "has_guard": "",
            "lighting": "",
            "crowd_day": "",
            "crowd_night": "",
            "zone_day": "",
            "zone_night": "",
            "notes": node["notes_hint"],
        })

    fieldnames = list(output_rows[0].keys())
    with open(OUT_MASTER_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Places + Forest + Google anchors: {len(place_nodes)}")
    print(f"Road segments processed         : {len(road_nodes)}")
    print(f"Total rows in Master CSV        : {len(output_rows)} -> {OUT_MASTER_CSV}")


if __name__ == "__main__":
    main()
