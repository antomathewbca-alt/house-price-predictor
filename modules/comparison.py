"""
Property Comparison Module
---------------------------
Compares multiple properties side-by-side across pricing, size, location accessibility,
and cost-benefit value ratings.
"""

import pandas as pd
from modules.prediction import predict_house_price


def compare_properties(property_list: list) -> dict:
    """
    Compare 2 to 4 property configurations.

    Each item in property_list should be a dict with:
        name, location, total_sqft, bhk, bath, balcony, area_type

    Returns:
        dict containing:
        - comparison_df: DataFrame with formatted metrics
        - best_value_pick: Property with highest overall value score
        - best_connectivity_pick: Property with highest infrastructure score
        - summary_insights: Key analytical takeaways
    """
    evaluated_props = []

    for idx, prop in enumerate(property_list):
        label = prop.get("name", f"Property {chr(65 + idx)}")
        loc = prop.get("location", "Whitefield")
        sqft = float(prop.get("total_sqft", 1200))
        bhk = int(prop.get("bhk", 2))
        bath = int(prop.get("bath", 2))
        balcony = int(prop.get("balcony", 1))
        area_type = prop.get("area_type", "Super built-up  Area")

        pred = predict_house_price(
            location=loc,
            total_sqft=sqft,
            bhk=bhk,
            bath=bath,
            balcony=balcony,
            area_type=area_type
        )

        infra_score = pred["infrastructure_score"]
        price_lakhs = pred["predicted_price_lakhs"]
        price_sqft = pred["price_per_sqft"]
        fv = pred["feature_values"]

        # Value Score (0 to 100):
        # Rewards higher infrastructure score & larger sqft, penalizes excessive price/sqft
        # Baseline price/sqft: 7000
        sqft_efficiency = min(1.2, sqft / (bhk * 550.0))
        price_factor = max(0.5, min(1.5, 7500.0 / max(3000.0, price_sqft)))
        value_score = round(min(99.0, max(20.0, (infra_score * 0.45) + (price_factor * 35.0) + (sqft_efficiency * 20.0))), 1)

        evaluated_props.append({
            "Label": label,
            "Location": loc,
            "BHK": bhk,
            "Total Sqft": sqft,
            "Bathrooms": bath,
            "Balconies": balcony,
            "Area Type": area_type,
            "Est. Price (₹ Lakhs)": price_lakhs,
            "Rate / Sqft (₹)": price_sqft,
            "Metro Dist (km)": fv["metro_km"],
            "Hospital Dist (km)": fv["hospital_km"],
            "IT Park Dist (km)": fv["it_park_km"],
            "Airport Dist (km)": fv["airport_km"],
            "Infra Score": infra_score,
            "Value Score": value_score,
            "Raw": pred
        })

    df_comp = pd.DataFrame(evaluated_props)

    # Determine winners
    best_value_prop = max(evaluated_props, key=lambda x: x["Value Score"])
    best_conn_prop = max(evaluated_props, key=lambda x: x["Infra Score"])
    lowest_rate_prop = min(evaluated_props, key=lambda x: x["Rate / Sqft (₹)"])

    insights = [
        f"🏆 **Top Overall Value:** {best_value_prop['Label']} in {best_value_prop['Location']} scored {best_value_prop['Value Score']}/100.",
        f"🚆 **Best Connectivity:** {best_conn_prop['Label']} leads with an Infrastructure Score of {best_conn_prop['Infra Score']}/100 (Metro at {best_conn_prop['Metro Dist (km)']} km).",
        f"💰 **Lowest Price Per Sqft:** {lowest_rate_prop['Label']} offers ₹{lowest_rate_prop['Rate / Sqft (₹)']:,}/sqft in {lowest_rate_prop['Location']}."
    ]

    return {
        "comparison_df": df_comp,
        "evaluated_props": evaluated_props,
        "best_value_pick": best_value_prop["Label"],
        "best_connectivity_pick": best_conn_prop["Label"],
        "insights": insights
    }
