"""
What-If Scenario Analysis Module
---------------------------------
Simulates real estate valuation impacts based on infrastructure developments
(e.g., upcoming metro lines, nearby IT parks, hospital construction)
and property enhancements.
"""

from modules.prediction import predict_house_price


def simulate_what_if_scenarios(
    location: str,
    total_sqft: float,
    bhk: int,
    bath: int,
    balcony: int = 1,
    area_type: str = "Super built-up  Area"
) -> dict:
    """
    Run baseline prediction and multiple infrastructure & renovation what-if simulations.

    Returns:
        dict containing baseline evaluation and scenario comparisons.
    """
    # 1. Baseline
    baseline = predict_house_price(
        location=location,
        total_sqft=total_sqft,
        bhk=bhk,
        bath=bath,
        balcony=balcony,
        area_type=area_type
    )

    base_price = baseline["predicted_price_lakhs"]
    base_fv = baseline["feature_values"]
    base_infra = baseline["infrastructure_score"]

    scenarios = []

    # Scenario 1: New Metro Station within 500 meters
    s1_distances = base_fv.copy()
    s1_distances["metro_km"] = 0.5
    s1_distances["infra_score"] = min(99.0, base_infra + 12.0)
    s1_pred = predict_house_price(
        location=location, total_sqft=total_sqft, bhk=bhk, bath=bath,
        balcony=balcony, area_type=area_type, custom_distances=s1_distances
    )
    s1_delta = round(s1_pred["predicted_price_lakhs"] - base_price, 2)
    s1_pct = round((s1_delta / base_price) * 100.0, 2) if base_price > 0 else 0.0
    scenarios.append({
        "Scenario": "🚇 Metro Station Opens Within 500m",
        "Description": f"Metro distance reduces from {base_fv['metro_km']} km to 0.5 km",
        "New Price (₹ Lakhs)": s1_pred["predicted_price_lakhs"],
        "Delta (₹ Lakhs)": s1_delta,
        "Percentage Change": f"+{s1_pct}%" if s1_delta >= 0 else f"{s1_pct}%"
    })

    # Scenario 2: Major IT Park Built Nearby (within 800m)
    s2_distances = base_fv.copy()
    s2_distances["it_park_km"] = 0.8
    s2_distances["infra_score"] = min(99.0, base_infra + 8.0)
    s2_pred = predict_house_price(
        location=location, total_sqft=total_sqft, bhk=bhk, bath=bath,
        balcony=balcony, area_type=area_type, custom_distances=s2_distances
    )
    s2_delta = round(s2_pred["predicted_price_lakhs"] - base_price, 2)
    s2_pct = round((s2_delta / base_price) * 100.0, 2) if base_price > 0 else 0.0
    scenarios.append({
        "Scenario": "💼 Major Tech / IT Park Opened (800m)",
        "Description": f"IT Hub proximity improves from {base_fv['it_park_km']} km to 0.8 km",
        "New Price (₹ Lakhs)": s2_pred["predicted_price_lakhs"],
        "Delta (₹ Lakhs)": s2_delta,
        "Percentage Change": f"+{s2_pct}%" if s2_delta >= 0 else f"{s2_pct}%"
    })

    # Scenario 3: Property Renovation (+200 sqft expansion & extra bathroom)
    s3_sqft = total_sqft + 200
    s3_bath = bath + 1
    s3_pred = predict_house_price(
        location=location, total_sqft=s3_sqft, bhk=bhk, bath=s3_bath,
        balcony=balcony, area_type=area_type
    )
    s3_delta = round(s3_pred["predicted_price_lakhs"] - base_price, 2)
    s3_pct = round((s3_delta / base_price) * 100.0, 2) if base_price > 0 else 0.0
    scenarios.append({
        "Scenario": "🔨 Home Extension (+200 sqft & Extra Bath)",
        "Description": f"Expanding from {total_sqft:.0f} to {s3_sqft:.0f} sqft with {s3_bath} baths",
        "New Price (₹ Lakhs)": s3_pred["predicted_price_lakhs"],
        "Delta (₹ Lakhs)": s3_delta,
        "Percentage Change": f"+{s3_pct}%" if s3_delta >= 0 else f"{s3_pct}%"
    })

    # Scenario 4: Combined Transit & Tech Boom (Metro + IT Park)
    s4_distances = base_fv.copy()
    s4_distances["metro_km"] = 0.5
    s4_distances["it_park_km"] = 0.8
    s4_distances["infra_score"] = min(99.0, base_infra + 18.0)
    s4_pred = predict_house_price(
        location=location, total_sqft=total_sqft, bhk=bhk, bath=bath,
        balcony=balcony, area_type=area_type, custom_distances=s4_distances
    )
    s4_delta = round(s4_pred["predicted_price_lakhs"] - base_price, 2)
    s4_pct = round((s4_delta / base_price) * 100.0, 2) if base_price > 0 else 0.0
    scenarios.append({
        "Scenario": "🚀 Dual Infrastructure Boom (Metro + IT SEZ)",
        "Description": "Both high-speed metro and major tech park launch adjacent to locality",
        "New Price (₹ Lakhs)": s4_pred["predicted_price_lakhs"],
        "Delta (₹ Lakhs)": s4_delta,
        "Percentage Change": f"+{s4_pct}%" if s4_delta >= 0 else f"{s4_pct}%"
    })

    # 5. Future Growth Projections (CAGR)
    cagr_rates = {"Conservative (6.0%)": 0.06, "Moderate (8.5%)": 0.085, "Aggressive (11.0%)": 0.11}
    growth_projections = []
    for horizon in [1, 3, 5, 10]:
        row = {"Horizon": f"{horizon} Year{'s' if horizon > 1 else ''}"}
        for name, rate in cagr_rates.items():
            proj_val = round(base_price * ((1.0 + rate) ** horizon), 2)
            row[name] = f"₹{proj_val}L"
        growth_projections.append(row)

    return {
        "baseline": baseline,
        "scenarios": scenarios,
        "growth_projections": growth_projections
    }
