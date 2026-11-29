"""
Location Intelligence & Nearby Facilities Analysis Module
-----------------------------------------------------------
Supports Bengaluru (Karnataka) & Kerala (Kochi, Trivandrum, Kozhikode, Thrissur, etc.)
Calculates distances between property coordinates and nearby amenities using the
Haversine mathematical formula:
   a = sin^2(Δlat / 2) + cos(lat1) * cos(lat2) * sin^2(Δlon / 2)
   d = 2 * R * atan2(√a, √(1-a))  (R = 6371 km)
"""

import os
import math
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
PLACES_CSV_PATH = os.path.join(DATASET_DIR, "nearby_places.csv")

EARTH_RADIUS_KM = 6371.0

# 10 Major Infrastructure Categories & Importance Weights
FACILITY_CATEGORIES = {
    "Railway Station": {"weight": 1.2},
    "Metro Station": {"weight": 1.5},
    "Airport": {"weight": 0.8},
    "Education": {"weight": 1.1},
    "Healthcare": {"weight": 1.4},
    "Transportation": {"weight": 1.0},
    "Shopping": {"weight": 0.9},
    "Employment": {"weight": 1.3},
    "Recreation": {"weight": 0.7},
    "Essential Services": {"weight": 0.8}
}

LOCALITY_COORDINATES = {
    # ===== BENGALURU =====
    "Whitefield": (12.9698, 77.7500),
    "Electronic City": (12.8452, 77.6602),
    "Sarjapur Road": (12.9103, 77.6850),
    "Indiranagar": (12.9784, 77.6408),
    "Koramangala": (12.9352, 77.6245),
    "Marathahalli": (12.9569, 77.7011),
    "Hebbal": (13.0358, 77.5971),
    "HSR Layout": (12.9121, 77.6446),
    "Bellandur": (12.9279, 77.6766),
    "JP Nagar": (12.9063, 77.5857),
    "Jayanagar": (12.9308, 77.5838),
    "Malleshwaram": (13.0031, 77.5702),
    "Rajaji Nagar": (12.9982, 77.5530),
    "Yelahanka": (13.1007, 77.5963),
    "Thanisandra": (13.0560, 77.6324),
    "Bannerghatta Road": (12.8950, 77.5980),
    "KR Puram": (13.0040, 77.6795),
    "Kengeri": (12.9080, 77.4815),
    "Devanahalli": (13.2483, 77.7126),
    "BTM Layout": (12.9166, 77.6101),

    # ===== KERALA =====
    # Kochi / Ernakulam
    "Kakkanad (Infopark)": (10.0159, 76.3419),
    "Marine Drive Kochi": (9.9814, 76.2758),
    "Panampilly Nagar": (9.9632, 76.2941),
    "Edappally (LuLu Mall)": (10.0248, 76.3075),
    "Kaloor": (9.9932, 76.2941),
    "Vyttila": (9.9671, 76.3204),
    "Aluva": (10.1076, 76.3516),
    "Palarivattom": (10.0076, 76.3052),
    "Thrikkakara": (10.0381, 76.3312),
    "Kalamassery": (10.0531, 76.3214),
    "Tripunithura": (9.9482, 76.3421),
    "Kadavanthra": (9.9674, 76.2991),
    "Fort Kochi": (9.9654, 76.2421),
    "Nedumbassery (Airport)": (10.1556, 76.3912),
    "Cheranallur": (10.0482, 76.2781),

    # Thiruvananthapuram (Trivandrum)
    "Kazhakkoottam (Technopark)": (8.5686, 76.8731),
    "Kowdiar": (8.5241, 76.9602),
    "Pattom": (8.5204, 76.9421),
    "Vellayambalam": (8.5142, 76.9581),
    "Sasthamangalam": (8.5081, 76.9682),
    "Medical College Trivandrum": (8.5241, 76.9281),
    "Karyavattom": (8.5632, 76.8841),
    "Technocity (Pallippuram)": (8.6012, 76.8481),
    "Thampanoor": (8.4871, 76.9532),
    "Sreekariyam": (8.5491, 76.9142),

    # Kozhikode (Calicut)
    "Calicut Cyberpark (Palazhi)": (11.2481, 75.8441),
    "Mavoor Road Calicut": (11.2581, 75.7891),
    "HiLITE City Calicut": (11.2562, 75.8341),
    "Thondayad Bypass Calicut": (11.2612, 75.8124),
    "Nadakkavu Calicut": (11.2694, 75.7781),
    "Calicut Beach Road": (11.2541, 75.7701),

    # Thrissur, Kottayam, Kollam, Kannur
    "Swaraj Round Thrissur": (10.5276, 76.2144),
    "Punkunnam Thrissur": (10.5412, 76.2081),
    "Sobha City (Puzhakkal)": (10.5512, 76.1891),
    "Kanjikuzhy Kottayam": (9.5891, 76.5412),
    "Chinnakada Kollam": (8.8872, 76.5912),
    "Payyambalam Kannur": (11.8712, 75.3581)
}

LOCALITY_STATE_MAP = {}
for loc_k, c in LOCALITY_COORDINATES.items():
    # Longitudes in Kerala are around 75-77 and lat 8.3-12.0
    # Coordinates in Bengaluru are around lat 12.8-13.3 and lon 77.4-77.8
    if c[1] < 76.8 or (c[0] < 12.0):
        LOCALITY_STATE_MAP[loc_k] = "Kerala"
    else:
        LOCALITY_STATE_MAP[loc_k] = "Bengaluru"


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great circle distance between two points on Earth using Haversine formula.
    """
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (math.sin(delta_phi / 2.0) ** 2 +
         math.cos(phi1) * math.cos(phi2) * (math.sin(delta_lambda / 2.0) ** 2))
    
    a = min(1.0, max(0.0, a))
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return float(EARTH_RADIUS_KM * c)


def get_locality_coordinates(locality_name: str) -> tuple:
    clean_name = str(locality_name).strip()
    if clean_name in LOCALITY_COORDINATES:
        return LOCALITY_COORDINATES[clean_name]

    for loc, coords in LOCALITY_COORDINATES.items():
        if loc.lower() in clean_name.lower() or clean_name.lower() in loc.lower():
            return coords

    try:
        from geopy.geocoders import Nominatim
        geolocator = Nominatim(user_agent="real_estate_locator_app")
        loc_res = geolocator.geocode(f"{clean_name}, India", timeout=3)
        if loc_res:
            return (loc_res.latitude, loc_res.longitude)
    except Exception:
        pass

    return (10.0159, 76.3419)  # Default Kakkanad, Kochi


def get_locality_state(locality_name: str) -> str:
    clean = str(locality_name).strip()
    return LOCALITY_STATE_MAP.get(clean, "Kerala" if "kochi" in clean.lower() or "trivandrum" in clean.lower() or "kerala" in clean.lower() else "Bengaluru")


def load_nearby_places(csv_path: str = PLACES_CSV_PATH) -> pd.DataFrame:
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return pd.DataFrame(columns=["name", "category", "latitude", "longitude", "state"])


def analyze_property_location(lat: float, lon: float, places_df: pd.DataFrame = None, state: str = None) -> dict:
    """
    Analyzes nearby facilities within the appropriate state or geographic region.
    """
    if places_df is None or places_df.empty:
        places_df = load_nearby_places()

    # Determine state by coordinates if not given
    if not state:
        state = "Kerala" if (lon < 76.8 or lat < 12.0) else "Bengaluru"

    # Filter places by state if state column exists
    if "state" in places_df.columns:
        regional_places = places_df[places_df["state"].str.lower() == state.lower()]
        if regional_places.empty:
            regional_places = places_df
    else:
        regional_places = places_df

    results = {}
    summary_rows = []

    target_categories = [
        "Railway Station",
        "Metro Station",
        "Airport",
        "Healthcare",
        "Education",
        "Transportation",
        "Shopping",
        "Employment",
        "Recreation",
        "Essential Services"
    ]

    for cat in target_categories:
        cat_df = regional_places[regional_places["category"].str.lower() == cat.lower()]
        if cat_df.empty:
            cat_df = regional_places[regional_places["category"].str.contains(cat.split()[0], case=False, na=False)]

        if not cat_df.empty:
            min_dist = float("inf")
            best_name = "Not Identified"
            best_lat = lat
            best_lon = lon

            for _, row in cat_df.iterrows():
                f_lat = float(row["latitude"])
                f_lon = float(row["longitude"])
                d = haversine_distance(lat, lon, f_lat, f_lon)
                if d < min_dist:
                    min_dist = d
                    best_name = str(row["name"]) if pd.notna(row["name"]) else f"{state} {cat}"
                    best_lat = f_lat
                    best_lon = f_lon

            rounded_dist = round(min_dist, 2)
            results[cat] = {
                "name": best_name,
                "distance_km": rounded_dist,
                "latitude": best_lat,
                "longitude": best_lon
            }
            summary_rows.append({
                "Category": cat,
                "Nearest Facility": best_name,
                "Distance (km)": rounded_dist,
                "Coordinates": f"{best_lat:.4f}, {best_lon:.4f}"
            })
        else:
            results[cat] = {
                "name": f"Regional {cat}",
                "distance_km": 4.5,
                "latitude": lat,
                "longitude": lon
            }
            summary_rows.append({
                "Category": cat,
                "Nearest Facility": f"Regional {cat}",
                "Distance (km)": 4.5,
                "Coordinates": f"{lat:.4f}, {lon:.4f}"
            })

    # Infrastructure score calculation
    category_benchmarks = {
        "Metro Station": (1.5, 6.0, 20),
        "Railway Station": (3.5, 15.0, 10),
        "Airport": (25.0, 50.0, 10),
        "Healthcare": (1.8, 7.0, 15),
        "Education": (1.5, 6.0, 10),
        "Transportation": (1.0, 4.0, 10),
        "Shopping": (2.5, 9.0, 10),
        "Employment": (3.0, 12.0, 15)
    }

    total_weight = 0
    earned_score = 0
    for cat_name, (ideal_d, max_d, weight) in category_benchmarks.items():
        if cat_name in results:
            d = results[cat_name]["distance_km"]
            if d <= ideal_d:
                ratio = 1.0
            elif d >= max_d:
                ratio = 0.1
            else:
                ratio = 1.0 - 0.9 * ((d - ideal_d) / (max_d - ideal_d))
            earned_score += ratio * weight
            total_weight += weight

    infra_score = round((earned_score / total_weight) * 100, 1) if total_weight > 0 else 75.0

    return {
        "state": state,
        "nearest_facilities": results,
        "infrastructure_score": infra_score,
        "summary_table": pd.DataFrame(summary_rows)
    }


def enrich_housing_dataset_with_amenities(housing_df: pd.DataFrame, places_df: pd.DataFrame = None) -> pd.DataFrame:
    if places_df is None or places_df.empty:
        places_df = load_nearby_places()

    df = housing_df.copy()
    unique_locations = df["location"].dropna().unique()
    loc_analysis_map = {}

    for loc in unique_locations:
        lat, lon = get_locality_coordinates(loc)
        state = get_locality_state(loc)
        analysis = analyze_property_location(lat, lon, places_df, state=state)
        fac = analysis["nearest_facilities"]
        loc_analysis_map[loc] = {
            "latitude": lat,
            "longitude": lon,
            "state": state,
            "metro_km": fac.get("Metro Station", {}).get("distance_km", 2.5),
            "railway_km": fac.get("Railway Station", {}).get("distance_km", 5.0),
            "airport_km": fac.get("Airport", {}).get("distance_km", 30.0),
            "hospital_km": fac.get("Healthcare", {}).get("distance_km", 1.8),
            "school_km": fac.get("Education", {}).get("distance_km", 1.2),
            "mall_km": fac.get("Shopping", {}).get("distance_km", 2.2),
            "it_park_km": fac.get("Employment", {}).get("distance_km", 3.0),
            "bus_stop_km": fac.get("Transportation", {}).get("distance_km", 0.6),
            "park_km": fac.get("Recreation", {}).get("distance_km", 1.5),
            "infra_score": analysis["infrastructure_score"]
        }

    for col in ["latitude", "longitude", "state", "metro_km", "railway_km", "airport_km",
                "hospital_km", "school_km", "mall_km", "it_park_km", "bus_stop_km", "park_km", "infra_score"]:
        df[col] = df["location"].map(lambda loc: loc_analysis_map.get(loc, {}).get(col, "Kerala" if col=="state" else 2.5))

    return df
