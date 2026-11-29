"""
End-to-End Verification Test Script for
PropTech AI: Bengaluru & Kerala Real Estate Predictor
"""

import os
import sys

base_dir = r"C:\Users\ANTO\.gemini\antigravity\scratch\House_Price_Real_Estate_Predictor"
sys.path.insert(0, base_dir)

print("="*60)
print("RUNNING MULTI-REGION (BENGALURU & KERALA) VERIFICATION")
print("="*60)

# 1. Location Analysis Tests
from location_analysis import (
    haversine_distance,
    analyze_property_location,
    get_locality_coordinates,
    get_locality_state
)

# Test Kerala: Kakkanad (Infopark) to CIAL Airport
k_lat, k_lon = get_locality_coordinates("Kakkanad (Infopark)")
airport_lat, airport_lon = 10.1556, 76.3912 # Cochin Airport
d_kerala = haversine_distance(k_lat, k_lon, airport_lat, airport_lon)
print(f"Kakkanad to Cochin Int'l Airport (COK): {d_kerala:.2f} km")
assert 15.0 <= d_kerala <= 30.0

analysis_kerala = analyze_property_location(k_lat, k_lon, state="Kerala")
print(f"Kakkanad Infrastructure Score: {analysis_kerala['infrastructure_score']}/100")
print(f"Nearby Facilities Count: {len(analysis_kerala['summary_table'])}")
assert len(analysis_kerala['summary_table']) == 10

# Test Bengaluru: Whitefield
b_lat, b_lon = get_locality_coordinates("Whitefield")
analysis_blr = analyze_property_location(b_lat, b_lon, state="Bengaluru")
print(f"Whitefield Infrastructure Score: {analysis_blr['infrastructure_score']}/100")

# 2. Prediction Tests
from modules.prediction import predict_house_price, get_available_locations

p_kerala = predict_house_price("Kakkanad (Infopark)", 1200, 2, 2)
print(f"\nML Prediction (Kakkanad 2BHK 1200 sqft): ₹ {p_kerala['predicted_price_lakhs']} Lakhs")
print(f"Rate / Sqft: ₹ {p_kerala['price_per_sqft']:,.0f}")
assert p_kerala["predicted_price_lakhs"] > 0
assert p_kerala["state"] == "Kerala"

p_blr = predict_house_price("Whitefield", 1200, 2, 2)
print(f"ML Prediction (Whitefield 2BHK 1200 sqft): ₹ {p_blr['predicted_price_lakhs']} Lakhs")
assert p_blr["state"] == "Bengaluru"

# 3. Available locations by region
k_locs = get_available_locations("Kerala")
b_locs = get_available_locations("Bengaluru")
print(f"\nAvailable Localities: Kerala={len(k_locs)}, Bengaluru={len(b_locs)}")
assert len(k_locs) > 10
assert len(b_locs) > 10

# 4. Affordability Test
from affordability import analyze_home_affordability
aff = analyze_home_affordability(125000, 15000, 1500000, p_kerala['predicted_price_lakhs'])
print(f"\nAffordability Status: {aff['affordability_status']}, EMI: ₹{aff['required_monthly_emi']:,.0f}")

# 5. PDF Generation Test
from modules.report import generate_pdf_report
pdf_data = generate_pdf_report(p_kerala, aff)
print(f"PDF Generated for Kerala property: {len(pdf_data):,} bytes")
assert len(pdf_data) > 3000

print("\n" + "="*60)
print("ALL MULTI-REGION & UI VERIFICATIONS PASSED SUCCESSFULLY!")
print("="*60)
