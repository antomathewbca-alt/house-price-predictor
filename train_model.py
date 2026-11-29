"""
Machine Learning Training Pipeline for Real Estate Value Predictor
Trains ensemble model for Bengaluru and Kerala properties with Location Intelligence.
"""

import os
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

from location_analysis import enrich_housing_dataset_with_amenities, load_nearby_places, get_locality_state

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "Bengaluru_House_Data.csv")
ENRICHED_PATH = os.path.join(BASE_DIR, "dataset", "Bengaluru_House_Data_Enriched.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "house_price_model.pkl")


def clean_bhk(val):
    if pd.isna(val):
        return 2
    match = re.search(r'\d+', str(val))
    return int(match.group()) if match else 2


def clean_total_sqft(val):
    if pd.isna(val):
        return 1200.0
    s = str(val).strip()
    if '-' in s:
        tokens = s.split('-')
        try:
            return (float(tokens[0]) + float(tokens[1])) / 2.0
        except Exception:
            return 1200.0
    try:
        return float(s)
    except Exception:
        match = re.search(r'\d+(\.\d+)?', s)
        return float(match.group()) if match else 1200.0


def train():
    print("Loading housing data (Bengaluru & Kerala)...")
    df = pd.read_csv(DATASET_PATH)

    df["bhk"] = df["size"].apply(clean_bhk)
    df["total_sqft"] = df["total_sqft"].apply(clean_total_sqft)
    df["bath"] = pd.to_numeric(df["bath"], errors="coerce").fillna(2).astype(int)
    df["balcony"] = pd.to_numeric(df["balcony"], errors="coerce").fillna(1).astype(int)
    df["location"] = df["location"].fillna("Kakkanad (Infopark)").astype(str)
    df["state"] = df["location"].apply(get_locality_state)
    df["area_type"] = df["area_type"].fillna("Super built-up  Area").astype(str)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["price", "total_sqft"])

    df["price_per_sqft"] = (df["price"] * 100000.0) / df["total_sqft"]

    print("Enriching dataset with Location Intelligence & Haversine distances...")
    places_df = load_nearby_places()
    df_enriched = enrich_housing_dataset_with_amenities(df, places_df)
    df_enriched.to_csv(ENRICHED_PATH, index=False)
    print(f"Enriched dataset saved with {len(df_enriched)} records across Bengaluru & Kerala.")

    categorical_features = ["location", "area_type", "state"]
    numeric_features = [
        "total_sqft", "bhk", "bath", "balcony",
        "metro_km", "hospital_km", "school_km", "it_park_km",
        "railway_km", "airport_km", "mall_km", "bus_stop_km", "park_km", "infra_score"
    ]

    X = df_enriched[categorical_features + numeric_features]
    y = df_enriched["price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
            ("num", StandardScaler(), numeric_features)
        ]
    )

    gb = GradientBoostingRegressor(n_estimators=180, learning_rate=0.08, max_depth=5, random_state=42)
    rf = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
    ensemble = VotingRegressor(estimators=[("gb", gb), ("rf", rf)])

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", ensemble)
    ])

    print("Training ML ensemble regressor...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)

    print(f"\nModel Evaluation Metrics:")
    print(f"R² Score: {r2:.4f}")
    print(f"MAE: ₹{mae:.2f} Lakhs")
    print(f"RMSE: ₹{rmse:.2f} Lakhs")

    locality_stats = df_enriched.groupby("location").agg(
        avg_price_per_sqft=("price_per_sqft", "mean"),
        avg_price=("price", "mean"),
        sample_count=("price", "count"),
        state=("state", "first"),
        metro_km=("metro_km", "first"),
        hospital_km=("hospital_km", "first"),
        school_km=("school_km", "first"),
        it_park_km=("it_park_km", "first"),
        infra_score=("infra_score", "first")
    ).to_dict(orient="index")

    model_payload = {
        "pipeline": pipeline,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "metrics": {"r2": r2, "mae": mae, "rmse": rmse},
        "unique_locations": sorted(df_enriched["location"].unique()),
        "unique_area_types": sorted(df_enriched["area_type"].unique()),
        "unique_states": sorted(df_enriched["state"].unique()),
        "locality_stats": locality_stats
    }

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model_payload, MODEL_PATH)
    print(f"Successfully saved trained model to {MODEL_PATH}")


if __name__ == "__main__":
    train()
