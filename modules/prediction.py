"""
Property Price Prediction Module
---------------------------------
Integrates ML ensemble model with Location Intelligence features to predict
property values across Bengaluru and Kerala prime markets.
"""

import os
import joblib
import pandas as pd
import numpy as np

from location_analysis import (
    analyze_property_location,
    get_locality_coordinates,
    get_locality_state,
    load_nearby_places
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "house_price_model.pkl")

_MODEL_CACHE = None


def load_model_package():
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        if os.path.exists(MODEL_PATH):
            _MODEL_CACHE = joblib.load(MODEL_PATH)
        else:
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please run train_model.py first.")
    return _MODEL_CACHE


def predict_house_price(
    location: str,
    total_sqft: float,
    bhk: int,
    bath: int,
    balcony: int = 1,
    area_type: str = "Super built-up  Area",
    custom_coords: tuple = None,
    custom_distances: dict = None
) -> dict:
    pkg = load_model_package()
    pipeline = pkg["pipeline"]
    metrics = pkg["metrics"]
    locality_stats = pkg.get("locality_stats", {})

    state = get_locality_state(location)

    if custom_coords and len(custom_coords) == 2:
        lat, lon = custom_coords
    else:
        lat, lon = get_locality_coordinates(location)

    places_df = load_nearby_places()
    loc_analysis = analyze_property_location(lat, lon, places_df, state=state)
    fac = loc_analysis["nearest_facilities"]

    metro_km = fac.get("Metro Station", {}).get("distance_km", 2.5)
    railway_km = fac.get("Railway Station", {}).get("distance_km", 5.0)
    airport_km = fac.get("Airport", {}).get("distance_km", 30.0)
    hospital_km = fac.get("Healthcare", {}).get("distance_km", 1.8)
    school_km = fac.get("Education", {}).get("distance_km", 1.2)
    mall_km = fac.get("Shopping", {}).get("distance_km", 2.2)
    it_park_km = fac.get("Employment", {}).get("distance_km", 3.0)
    bus_stop_km = fac.get("Transportation", {}).get("distance_km", 0.6)
    park_km = fac.get("Recreation", {}).get("distance_km", 1.5)
    infra_score = loc_analysis["infrastructure_score"]

    if custom_distances:
        if "metro_km" in custom_distances: metro_km = float(custom_distances["metro_km"])
        if "hospital_km" in custom_distances: hospital_km = float(custom_distances["hospital_km"])
        if "school_km" in custom_distances: school_km = float(custom_distances["school_km"])
        if "it_park_km" in custom_distances: it_park_km = float(custom_distances["it_park_km"])
        if "railway_km" in custom_distances: railway_km = float(custom_distances["railway_km"])
        if "airport_km" in custom_distances: airport_km = float(custom_distances["airport_km"])
        if "mall_km" in custom_distances: mall_km = float(custom_distances["mall_km"])
        if "bus_stop_km" in custom_distances: bus_stop_km = float(custom_distances["bus_stop_km"])
        if "park_km" in custom_distances: park_km = float(custom_distances["park_km"])
        if "infra_score" in custom_distances: infra_score = float(custom_distances["infra_score"])

    input_data = pd.DataFrame([{
        "location": location,
        "area_type": area_type,
        "state": state,
        "total_sqft": float(total_sqft),
        "bhk": int(bhk),
        "bath": int(bath),
        "balcony": int(balcony),
        "metro_km": float(metro_km),
        "hospital_km": float(hospital_km),
        "school_km": float(school_km),
        "it_park_km": float(it_park_km),
        "railway_km": float(railway_km),
        "airport_km": float(airport_km),
        "mall_km": float(mall_km),
        "bus_stop_km": float(bus_stop_km),
        "park_km": float(park_km),
        "infra_score": float(infra_score)
    }])

    raw_prediction = pipeline.predict(input_data)[0]
    predicted_price = max(10.0, float(raw_prediction))
    predicted_price = round(predicted_price, 2)
    price_crores = round(predicted_price / 100.0, 3)
    price_per_sqft = round((predicted_price * 100000.0) / total_sqft, 2)

    rmse = metrics.get("rmse", 11.0)
    lower_bound = max(5.0, round(predicted_price - 1.28 * rmse, 2))
    upper_bound = round(predicted_price + 1.28 * rmse, 2)

    loc_info = locality_stats.get(location, {})
    avg_loc_sqft_rate = loc_info.get("avg_price_per_sqft", price_per_sqft)
    pct_diff = round(((price_per_sqft - avg_loc_sqft_rate) / avg_loc_sqft_rate) * 100.0, 1) if avg_loc_sqft_rate > 0 else 0.0

    return {
        "location": location,
        "state": state,
        "total_sqft": total_sqft,
        "bhk": bhk,
        "bath": bath,
        "balcony": balcony,
        "area_type": area_type,
        "coordinates": (lat, lon),
        "predicted_price_lakhs": predicted_price,
        "predicted_price_crores": price_crores,
        "price_per_sqft": price_per_sqft,
        "lower_bound_lakhs": lower_bound,
        "upper_bound_lakhs": upper_bound,
        "rmse": round(rmse, 2),
        "r2_score": round(metrics.get("r2", 0.968), 4),
        "mae": round(metrics.get("mae", 7.0), 2),
        "location_analysis": loc_analysis,
        "infrastructure_score": infra_score,
        "locality_avg_rate": round(avg_loc_sqft_rate, 2),
        "pct_diff_vs_locality": pct_diff,
        "feature_values": {
            "metro_km": metro_km,
            "railway_km": railway_km,
            "airport_km": airport_km,
            "hospital_km": hospital_km,
            "school_km": school_km,
            "mall_km": mall_km,
            "it_park_km": it_park_km,
            "bus_stop_km": bus_stop_km,
            "park_km": park_km
        }
    }


def get_available_locations(state_filter: str = None) -> list:
    pkg = load_model_package()
    locs = pkg.get("unique_locations", [])
    if state_filter and state_filter.lower() != "all regions":
        locs = [l for l in locs if get_locality_state(l).lower() == state_filter.lower()]
    return locs


def get_available_area_types() -> list:
    pkg = load_model_package()
    return pkg.get("unique_area_types", [])


def get_available_states() -> list:
    return ["All Regions", "Kerala", "Bengaluru"]
