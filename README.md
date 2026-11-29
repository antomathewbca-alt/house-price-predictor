# Bengaluru House Price & Real Estate Value Predictor
## Featuring Location Intelligence & Nearby Facilities Analysis

An advanced Machine Learning and Geospatial Analytics application designed for predicting property values across Bengaluru and assessing surrounding urban infrastructure accessibility.

Developed as a comprehensive BCA Final-Year Project.

---

## 🌟 Key Features & Final Project Modules

1. **🏠 House Price Prediction:**
   - Multi-feature valuation engine considering BHK, Total Sqft, Bathrooms, Balconies, Locality, and straight-line distance to 10 urban amenities.
   - Outputs predicted property value in ₹ Lakhs and ₹ Crores, Rate per Sqft, and 90% Confidence Interval.
   - Ensemble model combining **Gradient Boosting** and **Random Forest** regressors ($R^2 = 0.9611$, MAE = ₹7.95 Lakhs).

2. **🛰️ Location Intelligence & Nearby Facilities Analysis:**
   - Analysis across 10 vital urban infrastructure categories:
     - **Railway:** Major junction stations
     - **Metro:** Purple, Green, Yellow, and Blue line stations
     - **Airport:** Kempegowda International Airport (BLR) & domestic terminals
     - **Education:** Premier universities, schools, and international academies
     - **Healthcare:** Multispecialty tertiary hospitals
     - **Transportation:** Bus interchanges & TTMC hubs
     - **Shopping:** Major retail malls and hypermarkets
     - **Employment:** Tech parks, SEZs, and business corridors
     - **Recreation:** Lakes, public botanical gardens, and sports arenas
     - **Essential Services:** Police stations, fire stations, and banks
   - **Haversine Distance Formula** implementation:
     $$a = \sin^2\left(\frac{\Delta \text{lat}}{2}\right) + \cos(\text{lat}_1)\cos(\text{lat}_2)\sin^2\left(\frac{\Delta \text{lon}}{2}\right)$$
     $$d = 2R \cdot \text{atan2}\left(\sqrt{a}, \sqrt{1-a}\right)$$
   - Composite **Location Infrastructure Score** (0–100 scale).

3. **💰 Home Affordability & EMI Calculator:**
   - Banking Debt-to-Income (DTI) compliance check (standard 45% cap).
   - Maximum affordable property purchase capacity based on household income.
   - Complete yearly amortization schedule.

4. **⚖️ Multi-Property Comparison:**
   - Side-by-side evaluation of up to 3 properties.
   - Value scoring algorithm combining price efficiency, space layout, and infrastructure score.

5. **🔮 What-If Scenario Simulation:**
   - Impact modeling: "What if a metro station opens within 500m?", "What if an IT park launches nearby?", "What if the property is renovated?"
   - Long-term compound appreciation forecast (CAGR at 6%, 8.5%, and 11%).

6. **📑 PDF Prediction Report:**
   - Downloadable executive appraisal report generated with ReportLab.
   - Includes property specs, valuation cards, 10-category amenity matrix, loan assessment, and model transparency metrics.

7. **🗺️ Interactive Facilities Map:**
   - Built with Folium.
   - Color-coded pins for property location, metro stations, hospitals, IT parks, schools, and shopping malls.
   - Proximity buffer rings (2 km and 5 km radius).

8. **📜 Prediction History:**
   - Persistent tracking of all valuations performed in the session.
   - One-click CSV export and history clearing.

9. **📊 Real Estate Analytics Dashboard:**
   - Market distribution across Bengaluru localities.
   - Locality rate rankings and price-versus-metro proximity trend analysis.

---

## 📁 Directory Structure

```
House_Price_Real_Estate_Predictor/
│
├── app.py                      # Main Streamlit Dashboard Application
├── affordability.py            # Financial EMI & Affordability Engine
├── location_analysis.py        # Location Intelligence, OSM & Haversine Distance Engine
├── train_model.py              # ML Training & Feature Enrichment Pipeline
├── verify_all.py               # End-to-end automated testing script
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
│
├── dataset/
│   ├── Bengaluru_House_Data.csv           # Base property sales dataset
│   ├── nearby_places.csv                  # 230+ Bengaluru infrastructure landmarks
│   └── Bengaluru_House_Data_Enriched.csv  # Feature-engineered dataset with distances
│
├── models/
│   └── house_price_model.pkl              # Serialized ML model and scalers
│
└── modules/
    ├── prediction.py           # Valuation prediction logic
    ├── comparison.py           # Multi-property comparative analytics
    ├── what_if.py              # Development scenario simulations
    └── report.py               # ReportLab PDF report generation
```

---

## 🚀 How to Run the Project

### 1. Set Workspace & Navigate
```bash
cd "C:\Users\ANTO\.gemini\antigravity\scratch\House_Price_Real_Estate_Predictor"
```

### 2. Verify or Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 📊 Model Evaluation Summary

| Metric | Score | Note |
| :--- | :--- | :--- |
| **Model Type** | Voting Regressor (GB + RF) | Non-linear tree ensemble |
| **$R^2$ Score** | **0.9611** (96.1%) | High variance explanation |
| **MAE** | **₹ 7.95 Lakhs** | Average absolute error |
| **RMSE** | **₹ 12.76 Lakhs** | Root mean square error |
| **Geospatial Features** | 10 Distance Metrics | Computed using Haversine algorithm |
