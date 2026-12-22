"""
Auto-populate ground-truth safety fields in bit_mesra_master_features.csv
using BIT Mesra campus rules + spatial gap/density geometry:
  - Girls Hostels (Hostel 8, Hostel 9): curfew 9 PM (21:00), guard=1, cctv=1, bright
  - Boys / Other Hostels: curfew 10 PM (22:00), guard=1, cctv=1, bright
  - Academic / Safety / Commercial hubs: guard/cctv where clustered, bright
  - High-gap / Jungle / River / Unpaved / Outer-boundary spots & roads:
      has_guard=0, has_cctv=0, lighting='dark', crowd_night='sunsan', zone_night='Red'
"""

import csv
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER_CSV = os.path.join(SCRIPT_DIR, "bit_mesra_master_features.csv")

GIRLS_HOSTELS = {"hostel 8", "hostel 9"}


def apply_rules(row):
    layer = row["layer"]
    name = row["name"].strip()
    lower = name.lower()
    kind = row["kind"]
    highway = row["highway"]
    surface = row["surface"]
    oh = row["opening_hours"]

    d_bld = float(row["distance_to_nearest_building"])
    d_hos = float(row["distance_to_hostel"])
    d_health = float(row["distance_to_health_centre"])
    d_river = float(row["distance_to_river"])
    d_forest = float(row["distance_to_forest"])
    d_bound = float(row["distance_to_campus_boundary"])
    b_dens = int(float(row["building_density_150m"]))
    r_conn = int(float(row["road_connectivity"]))

    # High spatial gap / isolated perimeter condition
    is_high_gap = (b_dens <= 1 and d_bld > 120.0) or (d_bld > 180.0)
    near_nature_risk = (d_forest < 110.0) or (d_river < 180.0) or (d_bound < 45.0)
    curfew_hour = ""

    # 1. HOSTELS (All have security guards, CCTV, bright lighting)
    if kind == "hostel":
        has_guard = 1
        has_cctv = 1
        lighting = "bright"
        crowd_day = "high"
        if lower in GIRLS_HOSTELS or "girl" in lower:
            curfew_hour = 21
            crowd_night = "low"  # Strict 9 PM gate close
            note_tag = "Girls Hostel (9 PM curfew, guard+CCTV)"
        else:
            curfew_hour = 22
            crowd_night = "medium"  # 10 PM curfew
            note_tag = "Boys/Campus Hostel (10 PM curfew, guard+CCTV)"
        zone_day = "Green"
        zone_night = "Green"

    # 2. SAFETY HUBS (Dispensary, Main Gate, Medical) -> 24x7 Guard + CCTV + Bright
    elif kind == "safety_hub" or any(k in lower for k in ("dispensary", "main gate", "medical")):
        has_guard = 1
        has_cctv = 1
        lighting = "bright"
        crowd_day = "high"
        crowd_night = "medium"
        zone_day = "Green"
        zone_night = "Green"
        note_tag = "24x7 Campus Safety/Gate hub (guard+CCTV)"

    # 3. FOREST / ISOLATED PERIMETER / RIVER SPOTS -> No guard, no CCTV, dark, sunsan
    elif layer == "forest" or kind in ("wood", "isolated_perimeter") or any(k in lower for k in ("boat", "mini port")):
        has_guard = 0
        has_cctv = 0
        lighting = "dark"
        crowd_day = "low"
        crowd_night = "sunsan"
        zone_day = "Yellow"
        zone_night = "Red"
        note_tag = "Forest/River isolated zone (no guard/CCTV, dark)"

    # 4. PARKS, GROUNDS & LAWNS -> Crowded daytime, dark/sunsan at night
    elif kind in ("park", "pitch", "sports_centre", "ground_park") or any(k in lower for k in ("lawn", "ground", "park", "playground", "rocket testing")):
        has_guard = 1 if ("upper lawn" in lower or "lower lawn" in lower) else 0
        has_cctv = 1 if (b_dens >= 4 and d_bld <= 80.0) else 0
        lighting = "moderate" if b_dens >= 3 else "dark"
        crowd_day = "high" if ("playground" in lower or "lawn" in lower) else "medium"
        crowd_night = "sunsan"
        zone_day = "Green" if crowd_day == "high" else "Yellow"
        zone_night = "Red"
        note_tag = "Open ground/park (safe daytime, sunsan/Red at night)"

    # 5. ACADEMIC BUILDINGS & LABS
    elif kind in ("academic", "educational_institution", "government", "theatre", "arts_centre"):
        has_guard = 1 if (b_dens >= 2 or d_bld <= 60.0) else 0
        has_cctv = 1 if (b_dens >= 2 or "library" in lower or "research" in lower or "lecture" in lower or "auditorium" in lower) else 0
        lighting = "bright" if b_dens >= 2 else "moderate"
        crowd_day = "high"
        crowd_night = "low" if b_dens >= 2 else "sunsan"
        zone_day = "Green"
        zone_night = "Yellow" if not is_high_gap else "Red"
        note_tag = "Academic building (high day crowd, quiet after hours)"

    # 6. CANTEENS, DHABAS, BANKS, SHOPS
    elif kind in ("restaurant", "cafe", "food_court", "shop", "bank", "atm", "commercial_hub"):
        late_open = any(t in oh for t in ("21:", "22:", "23:"))
        has_guard = 1 if kind in ("bank", "atm") else 0
        has_cctv = 1 if (b_dens >= 2 or kind in ("bank", "atm", "restaurant", "cafe", "food_court")) else 0
        lighting = "bright"
        crowd_day = "high"
        crowd_night = "medium" if late_open else "low"
        zone_day = "Green"
        zone_night = "Green" if late_open else "Yellow"
        note_tag = f"Commercial/Canteen ({oh or 'campus hours'})"

    # 7. CAMPUS ROADS (65 LineStrings)
    elif layer == "road":
        if highway == "track" or surface == "unpaved" or is_high_gap or near_nature_risk:
            has_guard = 0
            has_cctv = 0
            lighting = "dark" if (highway == "track" or surface == "unpaved" or d_forest < 100 or d_river < 160 or d_bld > 160) else "moderate"
            crowd_day = "low"
            crowd_night = "sunsan"
            zone_day = "Yellow"
            zone_night = "Red"
            note_tag = "Isolated/unpaved/perimeter road (high gap, no guard/CCTV)"
        elif (d_hos <= 85.0 or d_health <= 100.0 or d_bld <= 55.0) and b_dens >= 2:
            has_guard = 1 if (d_hos <= 75.0 or d_health <= 100.0) else 0
            has_cctv = 1 if (d_bld <= 50.0 and r_conn >= 2) else 0
            lighting = "bright"
            crowd_day = "high"
            crowd_night = "low"
            zone_day = "Green"
            zone_night = "Green" if (has_guard == 1 and lighting == "bright") else "Yellow"
            note_tag = "Core hostel/academic road (lit, nearby buildings)"
        else:
            has_guard = 0
            has_cctv = 0
            lighting = "moderate"
            crowd_day = "medium"
            crowd_night = "low"
            zone_day = "Green"
            zone_night = "Yellow"
            note_tag = "Internal campus connector road (moderate light)"

    # 8. OTHER / RESIDENTIAL / GUEST HOUSES / TRANSPORT
    else:
        if is_high_gap or near_nature_risk:
            has_guard = 0
            has_cctv = 0
            lighting = "dark"
            crowd_day = "low"
            crowd_night = "sunsan"
            zone_day = "Yellow"
            zone_night = "Red"
            note_tag = "Isolated/outer campus spot (high spatial gap)"
        else:
            has_guard = 1 if ("guest house" in lower or "transport" in lower) else 0
            has_cctv = 1 if ("guest house" in lower or "transport" in lower or b_dens >= 3) else 0
            lighting = "bright" if b_dens >= 3 else "moderate"
            crowd_day = "medium"
            crowd_night = "low"
            zone_day = "Green" if b_dens >= 3 else "Yellow"
            zone_night = "Yellow"
            note_tag = "Campus facility/residential spot"

    row["curfew_hour"] = curfew_hour
    row["has_cctv"] = has_cctv
    row["has_guard"] = has_guard
    row["lighting"] = lighting
    row["crowd_day"] = crowd_day
    row["crowd_night"] = crowd_night
    row["zone_day"] = zone_day
    row["zone_night"] = zone_night
    existing_note = (row.get("notes") or "").strip()
    if note_tag not in existing_note:
        row["notes"] = f"{note_tag} | {existing_note}" if existing_note else note_tag
    return row


def main():
    with open(MASTER_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    updated = [apply_rules(r) for r in rows]

    # Insert curfew_hour right after opening_hours
    base_fields = list(rows[0].keys())
    if "curfew_hour" not in base_fields:
        idx = base_fields.index("opening_hours") + 1
        base_fields.insert(idx, "curfew_hour")

    with open(MASTER_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=base_fields)
        writer.writeheader()
        writer.writerows(updated)

    # Print summary breakdown
    from collections import Counter
    print(f"Populated all {len(updated)} rows in {MASTER_CSV}")
    print("has_cctv   :", dict(Counter(r["has_cctv"] for r in updated)))
    print("has_guard  :", dict(Counter(r["has_guard"] for r in updated)))
    print("lighting   :", dict(Counter(r["lighting"] for r in updated)))
    print("crowd_day  :", dict(Counter(r["crowd_day"] for r in updated)))
    print("crowd_night:", dict(Counter(r["crowd_night"] for r in updated)))
    print("zone_day   :", dict(Counter(r["zone_day"] for r in updated)))
    print("zone_night :", dict(Counter(r["zone_night"] for r in updated)))


if __name__ == "__main__":
    main()
