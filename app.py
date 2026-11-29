"""
PropTech AI - Real Estate Valuation & Location Intelligence System
------------------------------------------------------------------
Supports Bengaluru (Karnataka) & Kerala (Kochi, Thiruvananthapuram, Kozhikode, Thrissur, etc.)
Modeled after Modern Enterprise Dashboard UI (Dark Navy Sidebar, Workspace Tabs, Login/Logout)
"""

import os
import sys
import datetime
import pandas as pd
import numpy as np
import streamlit as st

# Setup paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from location_analysis import (
    haversine_distance,
    get_locality_coordinates,
    get_locality_state,
    analyze_property_location,
    load_nearby_places,
    LOCALITY_COORDINATES
)
from affordability import (
    calculate_emi,
    analyze_home_affordability,
    generate_amortization_schedule
)
from modules.prediction import (
    predict_house_price,
    get_available_locations,
    get_available_area_types,
    get_available_states
)
from modules.comparison import compare_properties
from modules.what_if import simulate_what_if_scenarios
from modules.report import generate_pdf_report

# Streamlit Page Config
st.set_page_config(
    page_title="Choose Your Own Place",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------------------
# ADVANCED CSS STYLING (MATCHING ATTACHED REFERENCE UI)
# -------------------------------------------------------------
st.markdown("""
<style>
    /* Global Background & Typography */
    .stApp {
        background-color: #065F46;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    /* Dark Navy Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0F172A !important;
        color: #F1F5F9;
        border-right: 1px solid #1E293B;
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] label {
        color: #94A3B8 !important;
    }

    /* Sidebar Navigation Radio Buttons */
    div[data-testid="stRadio"] > div {
        background-color: #000000;
        gap: 4px;
    }
    div[data-testid="stRadio"] label {
        padding: 8px 12px;
        border-radius: 8px;
        cursor: pointer;
        transition: all 0.2s ease;
        font-size: 0.9rem;
    }
    div[data-testid="stRadio"] label:hover {
        background-color: #1E293B !important;
        color: #38BDF8 !important;
    }

    /* Header & Breadcrumb Bar */
    .top-breadcrumb {
        font-size: 0.82rem;
        color: #64748B;
        margin-bottom: 0.4rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .page-header-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.25rem;
    }
    .page-header-desc {
        font-size: 0.95rem;
        color: #64748B;
        margin-bottom: 1.4rem;
    }

    /* Custom Cards */
    .saas-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        margin-bottom: 1.2rem;
    }
    .metric-hero {
        font-size: 2.1rem;
        font-weight: 800;
        color: #0284C7;
        margin: 6px 0;
    }
    .metric-caption {
        font-size: 0.8rem;
        text-transform: uppercase;
        font-weight: 600;
        color: #64748B;
        letter-spacing: 0.5px;
    }

    /* Primary SaaS CTA Button */
    .sidebar-cta-btn {
        display: block;
        width: 100%;
        background-color: #0284C7;
        color: #FFFFFF !important;
        text-align: center;
        padding: 10px 16px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.92rem;
        text-decoration: none;
        margin: 12px 0 16px 0;
        box-shadow: 0 2px 4px rgba(2, 132, 199, 0.3);
    }

    /* Status Badges */
    .badge {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-kerala { background-color: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
    .badge-bengaluru { background-color: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
    .badge-prime { background-color: #FEF3C7; color: #B45309; border: 1px solid #FDE68A; }

    /* Account Profile Box in Sidebar */
    .user-profile-box {
        background-color: #1E293B;
        border-radius: 8px;
        padding: 12px;
        margin-top: 15px;
        border: 1px solid #334155;
    }
    .user-name {
        font-weight: 700;
        font-size: 0.9rem;
        color: #F8FAFC !important;
    }
    .user-role {
        font-size: 0.75rem;
        color: #94A3B8 !important;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# SESSION STATE & AUTHENTICATION INITIALIZATION
# -------------------------------------------------------------
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = True  # Default logged-in for immediate review, with full logout toggle

if "user_profile" not in st.session_state:
    st.session_state["user_profile"] = {
        "name": "Anto Joseph",
        "email": "anto.analyst@proptech.in",
        "role": "Senior Real Estate Analyst",
        "region_pref": "Kerala"
    }

if "selected_region" not in st.session_state:
    st.session_state["selected_region"] = "Kerala"

if "current_prediction" not in st.session_state:
    st.session_state["current_prediction"] = None

if "history" not in st.session_state:
    st.session_state["history"] = []

HISTORY_CSV_PATH = os.path.join(BASE_DIR, "dataset", "prediction_history.csv")
if os.path.exists(HISTORY_CSV_PATH):
    try:
        hist_df = pd.read_csv(HISTORY_CSV_PATH)
        st.session_state["history"] = hist_df.to_dict(orient="records")
    except Exception:
        pass


def record_history(pred_dict):
    record = {
        "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Region": pred_dict.get("state", "Kerala"),
        "Location": pred_dict["location"],
        "BHK": pred_dict["bhk"],
        "Total Sqft": pred_dict["total_sqft"],
        "Price (₹ Lakhs)": pred_dict["predicted_price_lakhs"],
        "Rate/Sqft (₹)": pred_dict["price_per_sqft"],
        "Infra Score": pred_dict["infrastructure_score"],
        "Metro (km)": pred_dict["feature_values"]["metro_km"],
        "IT Park (km)": pred_dict["feature_values"]["it_park_km"]
    }
    st.session_state["history"].append(record)
    try:
        pd.DataFrame(st.session_state["history"]).to_csv(HISTORY_CSV_PATH, index=False)
    except Exception:
        pass


# -------------------------------------------------------------
# LOGIN / SIGN-UP FORM (IF LOGGED OUT)
# -------------------------------------------------------------
if not st.session_state["logged_in"]:
    st.markdown("<br/><br/>", unsafe_allow_html=True)
    col_c1, col_card, col_c2 = st.columns([1, 1.4, 1])
    with col_card:
        st.markdown("""
        <div style="text-align: center; margin-bottom: 20px;">
            <div style="font-size: 2.2rem;">🛡️</div>
            <div style="font-size: 1.6rem; font-weight: 800; color: #0F172A;">Own Platform</div>
            <div style="font-size: 0.9rem; color: #64748B;">Bengaluru & Kerala Real Estate Intelligence System</div>
        </div>
        """, unsafe_allow_html=True)

        tab_login, tab_signup = st.tabs(["🔑 Sign In to Workspace", "📝 Register New Account"])

        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Work Email Address", value="anto.analyst@proptech.in")
                password = st.text_input("Password", type="password", value="••••••••••••")
                role_sel = st.selectbox("Operating Role", ["Real Estate Analyst", "Property Consultant", "Home Buyer", "Institutional Investor"], index=0)
                remember = st.checkbox("Keep me signed in on this device", value=True)
                login_btn = st.form_submit_button("Sign In to Platform", use_container_width=True)

                if login_btn:
                    st.session_state["logged_in"] = True
                    st.session_state["user_profile"] = {
                        "name": email.split("@")[0].replace(".", " ").title(),
                        "email": email,
                        "role": role_sel,
                        "region_pref": "Kerala"
                    }
                    st.success("Successfully authenticated. Loading workspace...")
                    st.rerun()

            st.markdown("---")
            st.markdown("**Quick One-Click Demo Logins:**")
            col_demo1, col_demo2 = st.columns(2)
            with col_demo1:
                if st.button("🌴 Kerala Analyst Demo", use_container_width=True):
                    st.session_state["logged_in"] = True
                    st.session_state["selected_region"] = "Kerala"
                    st.session_state["user_profile"] = {
                        "name": "Kochi Real Estate Advisor",
                        "email": "advisor@keralarealty.in",
                        "role": "Senior Consultant",
                        "region_pref": "Kerala"
                    }
                    st.rerun()
            with col_demo2:
                if st.button("🏙️ Bengaluru Investor Demo", use_container_width=True):
                    st.session_state["logged_in"] = True
                    st.session_state["selected_region"] = "Bengaluru"
                    st.session_state["user_profile"] = {
                        "name": "Bengaluru PropTech Investor",
                        "email": "investor@bangaloreprop.com",
                        "role": "Institutional Investor",
                        "region_pref": "Bengaluru"
                    }
                    st.rerun()

        with tab_signup:
            with st.form("signup_form"):
                new_name = st.text_input("Full Legal Name")
                new_email = st.text_input("Corporate / Personal Email")
                new_market = st.selectbox("Primary Operating Market", ["Kerala (Kochi, TVM, Calicut, Thrissur)", "Bengaluru (Tech Corridors & Suburbs)", "Both Markets"])
                new_pass = st.text_input("Choose Master Password", type="password")
                signup_btn = st.form_submit_button("Create PropTech Account", use_container_width=True)

                if signup_btn and new_name and new_email:
                    st.session_state["logged_in"] = True
                    st.session_state["selected_region"] = "Kerala" if "Kerala" in new_market else "Bengaluru"
                    st.session_state["user_profile"] = {
                        "name": new_name,
                        "email": new_email,
                        "role": "Registered Appraiser",
                        "region_pref": st.session_state["selected_region"]
                    }
                    st.success("Account created successfully!")
                    st.rerun()

    st.stop()


# -------------------------------------------------------------
# SIDEBAR (DARK NAVY - MATCHING REFERENCE IMAGE)
# -------------------------------------------------------------
with st.sidebar:
    # Branding
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 8px;">
        <div style="font-size: 1.8rem;">🛡️</div>
        <div>
            <div style="font-size: 1.25rem; font-weight: 800; color: #FFFFFF; line-height: 1.1;">Own Platform</div>
            <div style="font-size: 0.75rem; color: #94A3B8; letter-spacing: 0.5px;">VALUATION PLATFORM</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Primary Action CTA Button
    if st.button("🔍 + New Valuation Check", use_container_width=True):
        st.session_state["active_nav"] = "Property Valuation"
        st.rerun()

    st.markdown("<p style='font-size: 0.72rem; font-weight: 700; color: #64748B; margin-top: 15px; margin-bottom: 4px;'>WORKSPACE</p>", unsafe_allow_html=True)

    nav_options = [
        "📊 Dashboard Overview",
        "🏠 Property Valuation",
        "🛰️ Location Intelligence",
        "💰 Affordability Calculator",
        "⚖️ Property Comparison",
        "🔮 What-if Simulator",
        "📑 Prediction Reports",
        "🗺️ Facilities Geospatial Map",
        "📈 Market Analytics",
        "📜 Valuation History"
    ]

    if "active_nav" not in st.session_state:
        st.session_state["active_nav"] = "📊 Dashboard Overview"

    current_idx = 0
    for idx, opt in enumerate(nav_options):
        if st.session_state["active_nav"] in opt:
            current_idx = idx
            break

    selected_nav = st.radio("Navigation", nav_options, index=current_idx, label_visibility="collapsed")
    st.session_state["active_nav"] = selected_nav

    st.markdown("<p style='font-size: 0.72rem; font-weight: 700; color: #64748B; margin-top: 18px; margin-bottom: 4px;'>REGIONAL MARKET FILTER</p>", unsafe_allow_html=True)

    reg_choice = st.radio(
        "Region",
        ["🌴 Kerala", "🏙️ Bengaluru", "🌐 All Regions"],
        index=0 if st.session_state["selected_region"] == "Kerala" else (1 if st.session_state["selected_region"] == "Bengaluru" else 2),
        label_visibility="collapsed"
    )

    clean_reg = "Kerala" if "Kerala" in reg_choice else ("Bengaluru" if "Bengaluru" in reg_choice else "All Regions")
    if clean_reg != st.session_state["selected_region"]:
        st.session_state["selected_region"] = clean_reg
        st.rerun()

    # User Profile Section in Sidebar (Matching Reference Bottom Bar)
    st.markdown("<p style='font-size: 0.72rem; font-weight: 700; color: #64748B; margin-top: 20px; margin-bottom: 4px;'>ACCOUNT & USER</p>", unsafe_allow_html=True)

    user = st.session_state["user_profile"]
    st.markdown(f"""
    <div class="user-profile-box">
        <div class="user-name">👤 {user['name']}</div>
        <div class="user-role">{user['role']}</div>
        <div style="font-size: 0.7rem; color: #64748B; margin-top: 4px;">{user['email']}</div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🚪 Log Out", use_container_width=True):
        st.session_state["logged_in"] = False
        st.rerun()


# -------------------------------------------------------------
# MAIN CONTENT AREA (CLEAN SAAS LAYOUT)
# -------------------------------------------------------------
active_region = st.session_state["selected_region"]
region_filter_arg = None if active_region == "All Regions" else active_region
available_localities = get_available_locations(region_filter_arg)
available_areas = get_available_area_types()

# Top Breadcrumb Bar
st.markdown(f"<div class='top-breadcrumb'>WORKSPACE &gt; {selected_nav.split(' ', 1)[-1].upper()} &gt; {active_region.upper()} MARKET</div>", unsafe_allow_html=True)

# -------------------------------------------------------------
# VIEW 1: DASHBOARD OVERVIEW
# -------------------------------------------------------------
if "Dashboard Overview" in selected_nav:
    st.markdown("<div class='page-header-title'>📊 PropTech Valuation Dashboard</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-header-desc'>Executive real estate valuation metrics, regional benchmarks for Kerala & Bengaluru, and spatial intelligence indicators.</div>", unsafe_allow_html=True)

    enriched_csv = os.path.join(BASE_DIR, "dataset", "Bengaluru_House_Data_Enriched.csv")
    df_data = pd.read_csv(enriched_csv if os.path.exists(enriched_csv) else os.path.join(BASE_DIR, "dataset", "Bengaluru_House_Data.csv"))

    if active_region != "All Regions":
        df_view = df_data[df_data["state"] == active_region]
    else:
        df_view = df_data

    # Metric Cards Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="saas-card">
            <div class="metric-caption">PROPERTIES ANALYZED</div>
            <div class="metric-hero">{len(df_view):,}</div>
            <div style="font-size:0.8rem; color:#10B981; font-weight:600;">Active in {active_region}</div>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        median_price = df_view["price"].median()
        st.markdown(f"""
        <div class="saas-card">
            <div class="metric-caption">MEDIAN VALUATION</div>
            <div class="metric-hero">₹ {median_price:.1f}L</div>
            <div style="font-size:0.8rem; color:#64748B;">Across 1-5 BHK configurations</div>
        </div>
        """, unsafe_allow_html=True)

    with m3:
        avg_rate = (df_view["price"] * 100000.0 / df_view["total_sqft"]).mean()
        st.markdown(f"""
        <div class="saas-card">
            <div class="metric-caption">AVERAGE RATE / SQFT</div>
            <div class="metric-hero">₹ {avg_rate:,.0f}</div>
            <div style="font-size:0.8rem; color:#0284C7; font-weight:600;">Verified Market Average</div>
        </div>
        """, unsafe_allow_html=True)

    with m4:
        avg_infra = df_view["infra_score"].mean() if "infra_score" in df_view.columns else 85.0
        st.markdown(f"""
        <div class="saas-card">
            <div class="metric-caption">INFRASTRUCTURE ACCESSIBILITY</div>
            <div class="metric-hero">{avg_infra:.1f}<span style="font-size:1.1rem; color:#64748B;">/100</span></div>
            <div style="font-size:0.8rem; color:#8B5CF6; font-weight:600;">10 Urban Categories</div>
        </div>
        """, unsafe_allow_html=True)

    # Quick Jump to Action
    st.markdown("### **Market Highlights by Key Localities**")
    top_summary = df_view.groupby("location").agg(
        State=("state", "first"),
        Avg_Price_Lakhs=("price", "mean"),
        Avg_Sqft_Rate=("price", lambda x: ((x * 100000.0) / df_view.loc[x.index, "total_sqft"]).mean()),
        Avg_Metro_Km=("metro_km", "mean") if "metro_km" in df_view.columns else ("price", "count"),
        Infra_Score=("infra_score", "mean") if "infra_score" in df_view.columns else ("price", "count")
    ).reset_index().sort_values(by="Avg_Sqft_Rate", ascending=False).head(10)

    top_summary["Avg_Price_Lakhs"] = top_summary["Avg_Price_Lakhs"].round(2)
    top_summary["Avg_Sqft_Rate"] = top_summary["Avg_Sqft_Rate"].round(0)
    if "Infra_Score" in top_summary.columns:
        top_summary["Infra_Score"] = top_summary["Infra_Score"].round(1)

    st.dataframe(top_summary, use_container_width=True, hide_index=True)


# -------------------------------------------------------------
# VIEW 2: PROPERTY VALUATION
# -------------------------------------------------------------
elif "Property Valuation" in selected_nav:
    st.markdown("<div class='page-header-title'>🏠 Property Valuation Calculator</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='page-header-desc'>Machine Learning automated appraisal engine for <b>{active_region}</b> properties based on spatial connectivity.</div>", unsafe_allow_html=True)

    col_form, col_pred = st.columns([1.5, 1.1], gap="large")

    default_loc = available_localities[0] if available_localities else "Kakkanad (Infopark)"

    with col_form:
        st.markdown("#### **Input Property Parameters**")
        with st.form("val_form"):
            c1, c2 = st.columns(2)
            with c1:
                loc_val = st.selectbox("Locality / Micro-market", available_localities, index=0)
                bhk_val = st.selectbox("Bedrooms (BHK)", [1, 2, 3, 4, 5], index=1)
                bath_val = st.selectbox("Bathrooms", [1, 2, 3, 4, 5], index=1)
            with c2:
                sqft_val = st.number_input("Total Super Built-up Sqft", min_value=350, max_value=8000, value=1200, step=50)
                balcony_val = st.selectbox("Balconies", [0, 1, 2, 3], index=1)
                area_val = st.selectbox("Area Specification", available_areas, index=0)

            run_val = st.form_submit_button("⚡ Run Valuation & Nearby Facilities Analysis", use_container_width=True)

        if run_val or st.session_state["current_prediction"] is None:
            with st.spinner("Analyzing property location, calculating Haversine distances to 10 facilities..."):
                p_res = predict_house_price(
                    location=loc_val,
                    total_sqft=sqft_val,
                    bhk=bhk_val,
                    bath=bath_val,
                    balcony=balcony_val,
                    area_type=area_val
                )
                st.session_state["current_prediction"] = p_res
                record_history(p_res)

    curr = st.session_state["current_prediction"]

    with col_pred:
        st.markdown("#### **Valuation Summary**")
        if curr:
            loc_state = curr.get("state", "Kerala")
            badge_class = "badge-kerala" if loc_state == "Kerala" else "badge-bengaluru"
            st.markdown(f"""
            <div class="saas-card" style="border-left: 6px solid #0284C7;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span class="badge {badge_class}">{loc_state.upper()} MARKET</span>
                    <span style="font-size:0.8rem; color:#64748B;">R² Score: <b>{curr['r2_score']}</b></span>
                </div>
                <div style="font-size: 0.85rem; color:#64748B; margin-top:8px;">PREDICTED MARKET VALUE</div>
                <div style="font-size: 2.2rem; font-weight: 800; color:#0F172A; margin: 4px 0;">₹ {curr['predicted_price_lakhs']:.2f} Lakhs</div>
                <div style="font-size: 1.05rem; color:#475569; font-weight: 600;">(₹ {curr['predicted_price_crores']:.3f} Crores)</div>
                <hr style="margin: 12px 0; border: none; border-top: 1px solid #E2E8F0;"/>
                <div style="display:flex; justify-content:space-around;">
                    <div>
                        <div class="metric-caption">RATE / SQFT</div>
                        <div style="font-weight:700; color:#0D9488; font-size:1.15rem;">₹ {curr['price_per_sqft']:,.0f}</div>
                    </div>
                    <div>
                        <div class="metric-caption">INFRA SCORE</div>
                        <div style="font-weight:700; color:#7C3AED; font-size:1.15rem;">{curr['infrastructure_score']} / 100</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.info(f"**90% Confidence Interval:** ₹ {curr['lower_bound_lakhs']:.1f}L — ₹ {curr['upper_bound_lakhs']:.1f}L (Test RMSE ± ₹{curr['rmse']:.1f}L)")

    # Bottom Facilities Row
    if curr:
        st.markdown("---")
        st.markdown(f"#### **Nearest Urban Facilities for {curr['location']} ({curr.get('state', '')})**")
        fv = curr["feature_values"]
        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("🚇 Nearest Metro", f"{fv['metro_km']} km")
        b2.metric("🏥 Nearest Hospital", f"{fv['hospital_km']} km")
        b3.metric("🏫 Nearest School", f"{fv['school_km']} km")
        b4.metric("💼 IT / Business Hub", f"{fv['it_park_km']} km")
        b5.metric("✈️ Nearest Airport", f"{fv['airport_km']} km")


# -------------------------------------------------------------
# VIEW 3: LOCATION INTELLIGENCE
# -------------------------------------------------------------
elif "Location Intelligence" in selected_nav:
    st.markdown("<div class='page-header-title'>🛰️ Location Intelligence & Facilities Analysis</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='page-header-desc'>Proximity analysis for 10 infrastructure categories calculated using the Haversine formula across <b>{active_region}</b>.</div>", unsafe_allow_html=True)

    default_loc = available_localities[0] if available_localities else "Kakkanad (Infopark)"
    col_l1, col_l2 = st.columns([2, 1])
    with col_l1:
        loc_choice = st.selectbox("Select Locality to Examine", available_localities, index=0)

    lat, lon = get_locality_coordinates(loc_choice)
    loc_state = get_locality_state(loc_choice)
    analysis = analyze_property_location(lat, lon, state=loc_state)

    with col_l2:
        st.metric("Location Infrastructure Score", f"{analysis['infrastructure_score']} / 100", help="Weighted accessibility index combining Metro, Hospital, IT Hub, and Transit.")

    st.markdown(f"**Coordinates of {loc_choice} ({loc_state}):** Latitude `{lat:.4f}` | Longitude `{lon:.4f}`")

    st.markdown("### **Nearby Facilities Distance Matrix**")
    st.dataframe(analysis["summary_table"], use_container_width=True, hide_index=True)


# -------------------------------------------------------------
# VIEW 4: HOME AFFORDABILITY CALCULATOR
# -------------------------------------------------------------
elif "Affordability Calculator" in selected_nav:
    st.markdown("<div class='page-header-title'>💰 Home Affordability & Loan EMI Calculator</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-header-desc'>Financial purchasing capacity and banking Debt-to-Income (DTI) compliance assessment.</div>", unsafe_allow_html=True)

    default_target = st.session_state["current_prediction"]["predicted_price_lakhs"] if st.session_state["current_prediction"] else 75.0

    c_in, c_out = st.columns([1.2, 1.3], gap="large")

    with c_in:
        st.markdown("#### **Borrower Profile**")
        inc = st.number_input("Gross Monthly Income (₹)", 25000, 3000000, 125000, 5000)
        debts = st.number_input("Existing Monthly EMIs / Liabilities (₹)", 0, 500000, 15000, 2500)
        dp_lakhs = st.number_input("Down Payment Cash Available (₹ Lakhs)", 1.0, 500.0, 15.0, 1.0)
        rate = st.slider("Home Loan Rate (% p.a.)", 6.5, 12.5, 8.5, 0.1)
        tenure = st.selectbox("Tenure Duration (Years)", [5, 10, 15, 20, 25, 30], index=3)
        target_p = st.number_input("Target Property Valuation (₹ Lakhs)", 10.0, 1000.0, float(default_target), 5.0)

    aff_res = analyze_home_affordability(
        monthly_income=inc,
        existing_monthly_emi=debts,
        available_down_payment=dp_lakhs * 100000.0,
        property_price_lakhs=target_p,
        annual_rate_pct=rate,
        tenure_years=tenure
    )

    with c_out:
        st.markdown("#### **Affordability Verdict**")
        st.markdown(f"""
        <div class="saas-card" style="border-left: 6px solid {aff_res['status_color']};">
            <div class="metric-caption">ELIGIBILITY ASSESSMENT</div>
            <div style="font-size: 1.6rem; font-weight: 800; color:{aff_res['status_color']};">{aff_res['affordability_status']}</div>
            <div style="font-size: 0.9rem; color:#475569; margin-top: 6px;">{aff_res['recommendation']}</div>
        </div>
        """, unsafe_allow_html=True)

        k1, k2 = st.columns(2)
        k1.metric("Max Affordable Property", f"₹ {aff_res['max_affordable_property_lakhs']:.1f}L")
        k1.metric("Max Loan Eligible", f"₹ {aff_res['max_loan_eligible_lakhs']:.1f}L")
        k2.metric("Monthly EMI for Target", f"₹ {aff_res['required_monthly_emi']:,.0f}")
        k2.metric("Projected DTI Ratio", f"{aff_res['projected_dti_pct']}%", delta="Cap: 45%" if aff_res['projected_dti_pct']<=45 else "Exceeds 45%", delta_color="normal" if aff_res['projected_dti_pct']<=45 else "inverse")

    st.markdown("---")
    st.markdown("#### **Yearly Amortization Schedule**")
    amort_df = generate_amortization_schedule(aff_res["required_loan_lakhs"] * 100000.0, rate, tenure)
    if not amort_df.empty:
        st.dataframe(amort_df, use_container_width=True, hide_index=True)


# -------------------------------------------------------------
# VIEW 5: PROPERTY COMPARISON
# -------------------------------------------------------------
elif "Property Comparison" in selected_nav:
    st.markdown("<div class='page-header-title'>⚖️ Multi-Property Comparison</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-header-desc'>Cross-market side-by-side comparison between Kerala and Bengaluru localities.</div>", unsafe_allow_html=True)

    all_locs = get_available_locations()

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("### **Property 1 (Kerala)**")
        kerala_locs = get_available_locations("Kerala")
        p1_loc = st.selectbox("Location 1", kerala_locs, index=0, key="p1_loc")
        p1_sqft = st.number_input("Sqft 1", 400, 6000, 1200, key="p1_sqft")
        p1_bhk = st.selectbox("BHK 1", [1, 2, 3, 4], index=1, key="p1_bhk")
        p1_bath = st.selectbox("Baths 1", [1, 2, 3, 4], index=1, key="p1_bath")

    with c2:
        st.markdown("### **Property 2 (Kerala / Alternate)**")
        p2_loc = st.selectbox("Location 2", kerala_locs, index=min(1, len(kerala_locs)-1), key="p2_loc")
        p2_sqft = st.number_input("Sqft 2", 400, 6000, 1400, key="p2_sqft")
        p2_bhk = st.selectbox("BHK 2", [1, 2, 3, 4], index=2, key="p2_bhk")
        p2_bath = st.selectbox("Baths 2", [1, 2, 3, 4], index=2, key="p2_bath")

    with c3:
        st.markdown("### **Property 3 (Bengaluru)**")
        blr_locs = get_available_locations("Bengaluru")
        p3_loc = st.selectbox("Location 3", blr_locs, index=0, key="p3_loc")
        p3_sqft = st.number_input("Sqft 3", 400, 6000, 1200, key="p3_sqft")
        p3_bhk = st.selectbox("BHK 3", [1, 2, 3, 4], index=1, key="p3_bhk")
        p3_bath = st.selectbox("Baths 3", [1, 2, 3, 4], index=1, key="p3_bath")

    if st.button("⚖️ Run Cross-Market Comparative Valuation", use_container_width=True):
        props = [
            {"name": f"Property 1 ({p1_loc})", "location": p1_loc, "total_sqft": p1_sqft, "bhk": p1_bhk, "bath": p1_bath},
            {"name": f"Property 2 ({p2_loc})", "location": p2_loc, "total_sqft": p2_sqft, "bhk": p2_bhk, "bath": p2_bath},
            {"name": f"Property 3 ({p3_loc})", "location": p3_loc, "total_sqft": p3_sqft, "bhk": p3_bhk, "bath": p3_bath}
        ]
        comp_res = compare_properties(props)

        st.markdown("---")
        st.dataframe(comp_res["comparison_df"][["Label", "Location", "BHK", "Total Sqft", "Est. Price (₹ Lakhs)", "Rate / Sqft (₹)", "Metro Dist (km)", "IT Park Dist (km)", "Infra Score", "Value Score"]], use_container_width=True, hide_index=True)

        for ins in comp_res["insights"]:
            st.info(ins)


# -------------------------------------------------------------
# VIEW 6: WHAT-IF SIMULATOR
# -------------------------------------------------------------
elif "What-if Simulator" in selected_nav:
    st.markdown("<div class='page-header-title'>🔮 What-If Infrastructure Scenario Simulator</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-header-desc'>Simulate valuation impacts when new transit stations, tech parks, or home expansions launch.</div>", unsafe_allow_html=True)

    default_loc = available_localities[0] if available_localities else "Kakkanad (Infopark)"
    w_loc = st.selectbox("Select Locality for Simulation", available_localities, index=0)
    w_sqft = st.number_input("Base Sqft", 400, 6000, 1200)
    w_bhk = st.selectbox("BHK", [1, 2, 3, 4, 5], index=1)
    w_bath = st.selectbox("Baths", [1, 2, 3, 4, 5], index=1)

    whatif = simulate_what_if_scenarios(w_loc, w_sqft, w_bhk, w_bath)
    base_val = whatif["baseline"]["predicted_price_lakhs"]

    st.markdown(f"#### **Base Valuation:** ₹ **{base_val:.2f} Lakhs** (Infra Score: **{whatif['baseline']['infrastructure_score']} / 100**)")
    st.markdown("---")

    for sc in whatif["scenarios"]:
        s1, s2, s3 = st.columns([2, 1, 1])
        s1.markdown(f"**{sc['Scenario']}**\n\n<small>{sc['Description']}</small>", unsafe_allow_html=True)
        s2.markdown(f"**New Valuation:** ₹ {sc['New Price (₹ Lakhs)']:.2f}L")
        s3.markdown(f"**Impact:** :green[{sc['Percentage Change']}] (₹ {sc['Delta (₹ Lakhs)']}L)")
        st.markdown("<hr style='margin:4px 0;'/>", unsafe_allow_html=True)


# -------------------------------------------------------------
# VIEW 7: PREDICTION REPORTS (PDF)
# -------------------------------------------------------------
elif "Prediction Reports" in selected_nav:
    st.markdown("<div class='page-header-title'>📑 Official Valuation & Appraisal Report</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-header-desc'>Download executive PDF real estate appraisal documents formatted with ReportLab.</div>", unsafe_allow_html=True)

    pred = st.session_state["current_prediction"]
    if pred is None:
        st.warning("⚠️ No valuation has been executed yet. Visit '🏠 Property Valuation' first or generate a sample report below.")
        if st.button("Generate Sample Kakkanad (Kerala) Report"):
            pred = predict_house_price("Kakkanad (Infopark)", 1200, 2, 2)
            st.session_state["current_prediction"] = pred
            st.rerun()
    else:
        st.success(f"Report ready for **{pred['location']}** ({pred.get('state', '')}) — Predicted Value: **₹ {pred['predicted_price_lakhs']:.2f} Lakhs**")
        aff_sample = analyze_home_affordability(125000, 15000, 1500000, pred["predicted_price_lakhs"])

        with st.spinner("Generating PDF report..."):
            pdf_bytes = generate_pdf_report(pred, aff_sample)

        st.download_button(
            label="📥 Download Official PDF Appraisal Report",
            data=pdf_bytes,
            file_name=f"PropTech_Appraisal_{pred['location']}.pdf",
            mime="application/pdf",
            use_container_width=True
        )


# -------------------------------------------------------------
# VIEW 8: FACILITIES GEOSPATIAL MAP
# -------------------------------------------------------------
elif "Facilities Geospatial Map" in selected_nav:
    st.markdown("<div class='page-header-title'>🗺️ Facilities Geospatial Map</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='page-header-desc'>Interactive Folium map of <b>{active_region}</b> urban landmarks, transit hubs, and proximity zones.</div>", unsafe_allow_html=True)

    map_loc = st.selectbox("Center Property Pin", available_localities, index=0)
    p_lat, p_lon = get_locality_coordinates(map_loc)
    loc_state = get_locality_state(map_loc)

    places_all = load_nearby_places()
    regional_places = places_all[places_all["state"].str.lower() == loc_state.lower()] if "state" in places_all.columns else places_all

    import folium
    from streamlit_folium import st_folium

    m = folium.Map(location=[p_lat, p_lon], zoom_start=12, tiles="OpenStreetMap")

    folium.Marker(
        [p_lat, p_lon],
        popup=f"<b>Selected Property: {map_loc} ({loc_state})</b>",
        tooltip=f"Property: {map_loc}",
        icon=folium.Icon(color="red", icon="home", prefix="fa")
    ).add_to(m)

    folium.Circle(
        radius=2000, location=[p_lat, p_lon], color="#0284C7", fill=True, fill_opacity=0.08, tooltip="2 km Zone"
    ).add_to(m)

    category_colors = {
        "Metro Station": "blue",
        "Railway Station": "darkblue",
        "Airport": "black",
        "Healthcare": "green",
        "Education": "orange",
        "Transportation": "cadetblue",
        "Shopping": "purple",
        "Employment": "darkred",
        "Recreation": "lightgreen",
        "Essential Services": "gray"
    }

    for _, r in regional_places.iterrows():
        f_lat = float(r["latitude"])
        f_lon = float(r["longitude"])
        d = haversine_distance(p_lat, p_lon, f_lat, f_lon)
        if d <= 25.0:
            c = category_colors.get(r["category"], "blue")
            folium.Marker(
                [f_lat, f_lon],
                popup=f"<b>{r['name']}</b><br/>{r['category']}<br/>{d:.2f} km",
                tooltip=f"{r['category']}: {d:.2f} km",
                icon=folium.Icon(color=c, icon="info-sign")
            ).add_to(m)

    st_folium(m, width="100%", height=560)


# -------------------------------------------------------------
# VIEW 9: MARKET ANALYTICS
# -------------------------------------------------------------
elif "Market Analytics" in selected_nav:
    st.markdown("<div class='page-header-title'>📈 Real Estate Market Analytics</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-header-desc'>Rate rankings, price distributions, and amenity correlations across Kerala and Bengaluru.</div>", unsafe_allow_html=True)

    enriched_csv = os.path.join(BASE_DIR, "dataset", "Bengaluru_House_Data_Enriched.csv")
    df_m = pd.read_csv(enriched_csv if os.path.exists(enriched_csv) else os.path.join(BASE_DIR, "dataset", "Bengaluru_House_Data.csv"))

    tab_rates, tab_metro = st.tabs(["💰 Locality Price Rankings", "🚇 Metro Proximity Impact"])

    with tab_rates:
        st.markdown("#### **Top 15 Most Premium Localities (Rate / Sqft)**")
        df_m["rate_sqft"] = (df_m["price"] * 100000.0) / df_m["total_sqft"]
        top_l = df_m.groupby(["location", "state"])["rate_sqft"].mean().reset_index().sort_values(by="rate_sqft", ascending=False).head(15)
        top_l_chart = top_l.set_index("location")["rate_sqft"]
        st.bar_chart(top_l_chart)

    with tab_metro:
        st.markdown("#### **Impact of Metro Station Distance on Property Value**")
        if "metro_km" in df_m.columns:
            df_m["metro_tier"] = pd.cut(df_m["metro_km"], bins=[0, 2, 5, 10, 25], labels=["< 2 km", "2 - 5 km", "5 - 10 km", "> 10 km"])
            m_group = df_m.groupby("metro_tier", observed=False)["rate_sqft"].mean()
            st.bar_chart(m_group)


# -------------------------------------------------------------
# VIEW 10: VALUATION HISTORY
# -------------------------------------------------------------
elif "Valuation History" in selected_nav:
    st.markdown("<div class='page-header-title'>📜 Valuation History Log</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-header-desc'>Audit trail of all property evaluations conducted during this active session.</div>", unsafe_allow_html=True)

    if not st.session_state["history"]:
        st.info("No valuation history recorded yet. Conduct a valuation in '🏠 Property Valuation' to populate.")
    else:
        df_hist = pd.DataFrame(st.session_state["history"])
        st.dataframe(df_hist, use_container_width=True, hide_index=True)

        c_exp, c_clr = st.columns([1, 1])
        with c_exp:
            st.download_button(
                label="📥 Export History CSV",
                data=df_hist.to_csv(index=False).encode('utf-8'),
                file_name="proptech_valuation_history.csv",
                mime="text/csv",
                use_container_width=True
            )
        with c_clr:
            if st.button("🗑️ Clear Valuation Log", use_container_width=True):
                st.session_state["history"] = []
                if os.path.exists(HISTORY_CSV_PATH):
                    try: os.remove(HISTORY_CSV_PATH)
                    except Exception: pass
                st.rerun()

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #94A3B8; font-size: 0.8rem;'>"
    "PropTech AI Real Estate Platform • Multi-Market Intelligence (Bengaluru & Kerala) • "
    "Haversine Geospatial Analytics & Voting Regressor Ensemble"
    "</div>",
    unsafe_allow_html=True
)
