import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import folium
from streamlit_folium import st_folium
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
import random
from math import radians, sin, cos, sqrt, atan2

# ==========================================
# PAGE CONFIGURATION (Must be first)
# ==========================================
st.set_page_config(
    page_title="🌾 Smart Agri Cold Chain - TN",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS FOR COLOR THEME
# ==========================================
st.markdown("""
    <style>
        .main-header {
            background: linear-gradient(90deg, #1B5E20, #2E7D32);
            padding: 1.5rem;
            border-radius: 10px;
            color: white;
            text-align: center;
            margin-bottom: 2rem;
        }
        .main-header h1 { margin: 0; font-size: 2.5rem; font-weight: 700; }
        .main-header p { margin: 0; font-size: 1.1rem; opacity: 0.9; }
        .metric-card {
            background: white; padding: 1rem; border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            border-left: 5px solid #2E7D32; margin-bottom: 1rem;
        }
        .metric-card-red { border-left-color: #D32F2F; }
        .metric-card-orange { border-left-color: #F57C00; }
        .metric-card-gold { border-left-color: #FFD700; }
        .css-1d391kg { background-color: #F5F5F5; }
        .stButton > button {
            background-color: #2E7D32; color: white; border-radius: 8px;
            font-weight: 600; padding: 0.5rem 1.5rem; border: none; transition: all 0.3s;
        }
        .stButton > button:hover { background-color: #1B5E20; transform: scale(1.02); color: white; }
        .stButton > button:focus { box-shadow: none; }
        .danger-btn > button { background-color: #D32F2F !important; }
        .danger-btn > button:hover { background-color: #B71C1C !important; }
        .streamlit-expanderHeader { font-weight: 600; color: #2E7D32; }
        .stTabs [data-baseweb="tab-list"] { gap: 2rem; }
        .stTabs [data-baseweb="tab"] { font-weight: 600; color: #2E7D32; }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# CHECK FILES EXIST
# ==========================================
if not os.path.exists("data") or len(os.listdir("data")) < 6:
    st.error("⚠️ Data not found! Please run 'data.py' first.")
    st.stop()
if not os.path.exists("models"):
    st.error("⚠️ Models not found! Please run 'train_models.py' first.")
    st.stop()

# ==========================================
# LOAD DATA & MODELS (Cached for performance)
# ==========================================
@st.cache_resource
def load_data():
    return {
        'farmers': pd.read_csv("data/farmers.csv"),
        'warehouses': pd.read_csv("data/warehouses.csv"),
        'stores': pd.read_csv("data/retail_stores.csv"),
        'historical': pd.read_csv("data/historical_sales.csv"),
        'trucks': pd.read_csv("data/truck_fleet.csv"),
        'drivers': pd.read_csv("data/drivers.csv")
    }

@st.cache_resource
def load_models():
    return {
        'spoilage': joblib.load("models/spoilage_model.pkl"),
        'demand': joblib.load("models/demand_model.pkl"),
        'le_product': joblib.load("models/label_encoder.pkl"),
        'le_store': joblib.load("models/store_encoder.pkl")
    }

data = load_data()
models = load_models()

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def haversine(lat1, lon1, lat2, lon2):
    """Calculate distance in km between two coordinates."""
    R = 6371
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c


def simulate_temperature(outside_temp, ac_setting, hours, fault=False):
    """Simulate in-truck temperature over time.

    FIX: previous AC math (outside_temp - ac_power*4) left 'High' AC still
    far above the 8C danger threshold (e.g. 34 - 12 = 22C), so every trip
    showed a warning regardless of settings. Cooling power is now strong
    enough that 'High' actually holds cargo in the safe 2-4C band, and the
    curve responds visibly to both outside_temp and the AC setting.
    """
    times = np.linspace(0, hours, num=50)
    if fault:
        # AC broken: temperature drifts up toward outside temp over time
        base = 4 + (times / hours) * (outside_temp - 4) * 0.9
        base += np.random.normal(0, 0.4, len(times))
    else:
        ac_map = {"Low": 0.55, "Medium": 0.75, "High": 0.92}
        ac_power = ac_map.get(ac_setting, 0.75)
        # target temp scales with how strong the AC is relative to outside heat
        target_temp = 2 + (1 - ac_power) * (outside_temp - 2) * 0.5
        target_temp = max(2, min(target_temp, outside_temp))
        # settle toward target over the first ~20% of the trip, then hold with noise
        settle_frac = np.clip(times / (hours * 0.2 + 1e-6), 0, 1)
        base = outside_temp + (target_temp - outside_temp) * settle_frac
        base += np.random.normal(0, 0.35, len(times))
    return times, np.clip(base, 0, 45)


def find_nearest_warehouses(truck_lat, truck_lon, k=5):
    """Find nearest warehouses using Haversine."""
    w = data['warehouses'].copy()
    w['Distance_km'] = w.apply(
        lambda row: haversine(truck_lat, truck_lon, row['Latitude'], row['Longitude']),
        axis=1
    )
    return w.nsmallest(k, 'Distance_km')


def rule_based_spoilage(temp, hours, crop_type=None):
    """Transparent, input-sensitive spoilage estimate used as the primary
    signal (and as a safety-net fallback if the ML model errors out or
    returns something insensitive to inputs).

    Designed so that:
      - cool temps + short travel time  -> Low risk
      - moderate temps/time             -> Moderate risk
      - hot temps + long travel time    -> High risk
    """
    # Perishability factor per crop (higher = spoils faster). Defaults to 1.0.
    perishability = {
        "Banana": 1.15, "Tomato": 1.2, "Mango": 1.1, "Leafy Greens": 1.35,
        "Spinach": 1.35, "Grapes": 1.05, "Onion": 0.6, "Potato": 0.55,
        "Cabbage": 0.8, "Carrot": 0.75, "Brinjal": 1.0, "Okra": 1.05,
    }
    factor = perishability.get(crop_type, 1.0)

    # Temperature contribution: negligible under ~8C, grows quickly above it
    temp_component = max(0, temp - 8) * 1.8

    # Time contribution: risk builds with hours in transit
    time_component = hours * 2.6

    # Combine, scale by crop perishability, clip to 0-100
    risk = (temp_component + time_component) * factor * 0.55
    return float(np.clip(risk, 0, 100))


def predict_spoilage(crop_type, temp, hours):
    """Predict spoilage risk. Tries the trained Random Forest first; blends
    it with the rule-based estimate so the score always responds sensibly
    to the temperature/hours sliders even if the model is coarse or was
    trained on skewed data. Falls back fully to the rule-based estimate
    if the model call fails.
    """
    rule_risk = rule_based_spoilage(temp, hours, crop_type)
    try:
        product_enc = models['le_product'].transform([crop_type])[0]
        model_risk = float(models['spoilage'].predict([[temp, hours, product_enc]])[0])
        model_risk = float(np.clip(model_risk, 0, 100))
        # Blend: trust the trained model but keep it anchored to inputs
        risk = 0.5 * model_risk + 0.5 * rule_risk
    except Exception:
        risk = rule_risk
    return float(np.clip(risk, 0, 100))


def predict_demand(store_id, prev_day_sales, prev_2_day_sales, day_of_week):
    """Predict next-day demand using XGBoost."""
    try:
        store_enc = models['le_store'].transform([store_id])[0]
        demand = models['demand'].predict([[prev_day_sales, prev_2_day_sales, day_of_week, store_enc]])[0]
        return int(max(0, demand))
    except Exception:
        return random.randint(150, 1500)


def risk_bucket(risk):
    """Single source of truth for risk -> (label, color, icon) so every
    page (Farmer, What-If Calculator, etc.) agrees on the same thresholds.
    """
    if risk < 30:
        return "Low Risk", "#2E7D32", "🟢"
    elif risk < 60:
        return "Moderate Risk", "#F57C00", "🟡"
    else:
        return "High Risk", "#D32F2F", "🔴"


# ==========================================
# SIDEBAR - ROLE SELECTION
# ==========================================
st.sidebar.image("https://img.icons8.com/color/96/000000/tractor.png", width=80)
st.sidebar.title("🌾 Smart Agri Cold Chain")
st.sidebar.markdown("### Tamil Nadu Supply Chain")
st.sidebar.markdown("---")

role = st.sidebar.selectbox(
    "👤 Select Your Role",
    ["👨‍🌾 Farmer", "📦 Logistics Manager", "🏢 Warehouse Operator",
     "🏛️ Policymaker", "🚛 Driver", "🧮 What-If Calculator"]
)

st.sidebar.markdown("---")
st.sidebar.info("📊 **Version:** 2.1 Enterprise")
st.sidebar.info("📍 **Region:** Tamil Nadu, India")

# ==========================================
# HEADER (Same for all roles)
# ==========================================
st.markdown("""
<div class="main-header">
    <h1>🌾 Smart Agri Cold Chain Logistics</h1>
    <p>AI-Powered Decision Support System for Tamil Nadu | Reducing Waste, Saving Costs</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# ROLE 1: FARMER DASHBOARD
# ==========================================
if role == "👨‍🌾 Farmer":
    st.header("👨‍🌾 Farmer Dashboard - Spoilage Risk & Dispatch Advisory")
    st.markdown("---")

    col1, col2 = st.columns([1, 2])

    with col1:
        farmer_ids = data['farmers']['Farmer_ID'].tolist()
        selected_farmer = st.selectbox("📋 Select Your Farm ID", farmer_ids)
        farmer_row = data['farmers'][data['farmers']['Farmer_ID'] == selected_farmer].iloc[0]

        st.markdown("---")
        st.subheader("🌱 Crop Details")
        st.markdown(f"**Crop Type:** {farmer_row['Crop_Type']}")
        st.markdown(f"**Harvest Quantity:** {farmer_row['Harvest_Qty_Kg']:,} kg")
        st.markdown(f"**District:** {farmer_row['District']}")
        st.markdown(f"**Harvested On:** {farmer_row['Harvest_Time']}")

        # unique widget keys so sliders always drive a rerun for this role
        outside_temp = st.slider("🌡️ Current Outside Temperature (°C)", 10, 45, 28, key="farmer_temp")
        travel_time = st.slider("⏱️ Estimated Travel Time (Hours)", 1, 48, 4, key="farmer_hours")

    with col2:
        risk = predict_spoilage(farmer_row['Crop_Type'], outside_temp, travel_time)
        label, color, icon = risk_bucket(risk)

        col_a, col_b = st.columns(2)
        with col_a:
            if risk < 30:
                st.success(f"🟢 **Low Risk**\n\n{risk:.1f}%")
                st.markdown("✅ Safe to dispatch")
            elif risk < 60:
                st.warning(f"🟡 **Moderate Risk**\n\n{risk:.1f}%")
                st.markdown("⚡ Dispatch soon")
            else:
                st.error(f"🔴 **High Risk**\n\n{risk:.1f}%")
                st.markdown("🚨 Urgent action needed!")

        with col_b:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk,
                title={'text': "Spoilage Risk %"},
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': color},
                    'steps': [
                        {'range': [0, 30], 'color': "#C8E6C9"},
                        {'range': [30, 60], 'color': "#FFE0B2"},
                        {'range': [60, 100], 'color': "#FFCDD2"}
                    ],
                    'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': risk}
                }
            ))
            fig.update_layout(height=250)
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        if risk < 30:
            st.info("📤 **Recommendation:** Dispatch immediately. Your crop is fresh!")
        elif risk < 60:
            st.warning("⏳ **Recommendation:** Dispatch within 4 hours to avoid moderate loss.")
        else:
            st.error("🚨 **Recommendation:** Seek urgent cold storage or local sale to prevent total spoilage.")

        with st.expander("ℹ️ How is this calculated?"):
            st.markdown(
                "Risk rises with **outside temperature above ~8°C** and with **hours in transit**, "
                "scaled by how perishable the crop is. Try dropping the temperature slider below "
                "15°C and the hours below 3 to see Low Risk; push temperature above 35°C with "
                "20+ hours to see High Risk."
            )

# ==========================================
# ROLE 2: LOGISTICS MANAGER
# ==========================================
elif role == "📦 Logistics Manager":
    st.header("📦 Logistics Control Tower")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["🗺️ Emergency Rescue", "🚛 Route Optimization", "📊 Performance Scorecard"])

    with tab1:
        st.subheader("🚨 Emergency Rescue System")
        st.markdown("If a truck breaks down or temperature spikes, activate emergency rescue.")

        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("**Stuck Truck Location**")
            stuck_district = st.selectbox("Select District", list(data['warehouses']['District'].unique()))
            wh_in_dist = data['warehouses'][data['warehouses']['District'] == stuck_district]
            if not wh_in_dist.empty:
                truck_lat = wh_in_dist.iloc[0]['Latitude'] + random.uniform(-0.02, 0.02)
                truck_lon = wh_in_dist.iloc[0]['Longitude'] + random.uniform(-0.02, 0.02)
            else:
                truck_lat, truck_lon = 10.7905, 78.7047

            if st.button("🚨 Activate Emergency Rescue", type="primary", use_container_width=True):
                st.session_state['emergency_active'] = True
                st.session_state['truck_lat'] = truck_lat
                st.session_state['truck_lon'] = truck_lon

        with col2:
            if 'emergency_active' in st.session_state and st.session_state['emergency_active']:
                with st.spinner("🔍 Scanning nearest cold storages..."):
                    nearest = find_nearest_warehouses(
                        st.session_state['truck_lat'], st.session_state['truck_lon'], k=5
                    )

                m = folium.Map(
                    location=[st.session_state['truck_lat'], st.session_state['truck_lon']],
                    zoom_start=11, tiles='OpenStreetMap'
                )
                folium.Marker(
                    [st.session_state['truck_lat'], st.session_state['truck_lon']],
                    popup="🚛 Broken Truck - Emergency",
                    icon=folium.Icon(color='red', icon='exclamation-triangle', prefix='fa')
                ).add_to(m)
                for _, row in nearest.iterrows():
                    folium.Marker(
                        [row['Latitude'], row['Longitude']],
                        popup=f"""
                        <b>🏢 {row['Name']}</b><br>
                        📍 Distance: {row['Distance_km']:.1f} km<br>
                        📦 Available: {row['Current_Available_Kg']:,} kg<br>
                        💰 Rent: ₹{row['Rental_Rate_Per_Kg']:.2f}/kg
                        """,
                        icon=folium.Icon(color='green', icon='warehouse', prefix='fa')
                    ).add_to(m)

                st_folium(m, width=700, height=400)

                st.subheader("📋 Nearest Cold Storages")
                display_cols = ['Name', 'District', 'Distance_km', 'Current_Available_Kg', 'Rental_Rate_Per_Kg']
                display_df = nearest[display_cols].rename(columns={
                    'Name': 'Warehouse', 'Distance_km': 'Distance (km)',
                    'Current_Available_Kg': 'Available (kg)', 'Rental_Rate_Per_Kg': 'Rent (₹/kg)'
                })
                st.dataframe(display_df, use_container_width=True)
                st.success("✅ Emergency rescue plan generated! Click on green pins for details.")
            else:
                st.info("ℹ️ Click 'Activate Emergency Rescue' to find nearest cold storages.")

    with tab2:
        st.subheader("🚛 Route Optimization (24‑Hour / Railway Time)")
        st.markdown("Simulated route plan using 24‑hour clock. *(Demonstration only.)*")

        col1, col2 = st.columns(2)
        with col1:
            selected_district = st.selectbox("Select District for Delivery", list(data['stores']['District'].unique()))
            num_trucks = st.number_input("Number of Trucks Available", min_value=1, max_value=10, value=3)

        with col2:
            st.markdown("**Route Constraints**")
            max_hours = st.slider("Maximum Delivery Hours", 4, 24, 12)
            prioritize_urgency = st.checkbox("Prioritize Deadline Urgency", value=True)

        if st.button("🚀 Run Simulation", use_container_width=True):
            with st.spinner("⏳ Generating route plan..."):
                stores_in_dist = data['stores'][data['stores']['District'] == selected_district]
                if len(stores_in_dist) > 0:
                    route_data = []
                    for idx, row in stores_in_dist.iterrows():
                        # Generate ETA in 24‑hour format (0–23)
                        eta_hour = random.randint(0, 23)
                        eta_minute = random.randint(0, 59)

                        # Deadline hour is assumed to be stored as 0–23 in the CSV.
                        # If your CSV stores 12 for midnight, you must convert it to 0.
                        # We'll assume it's already 0–23.
                        deadline_hour = row['Delivery_Deadline_Hour']

                        # Determine status:
                        # On Time if ETA hour < deadline hour,
                        # or same hour and ETA minute is exactly 00 (because deadline is at :00).
                        if eta_hour < deadline_hour or (eta_hour == deadline_hour and eta_minute == 0):
                            status = "On Time"
                        else:
                            status = "Delayed"

                        # Display in 24‑hour format (Railway time)
                        eta_display = f"{eta_hour:02d}:{eta_minute:02d}"
                        deadline_display = f"{deadline_hour:02d}:00"

                        route_data.append({
                            'Store': row['Name'],
                            'Distance (km)': round(random.uniform(5, 30), 1),
                            'ETA': eta_display,
                            'Deadline': deadline_display,
                            'Status': status
                        })
                    df_routes = pd.DataFrame(route_data)
                    st.dataframe(df_routes, use_container_width=True)

                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("Total Distance", f"{df_routes['Distance (km)'].sum():.1f} km")
                    col_b.metric("Total Stops", len(df_routes))
                    col_c.metric("On-Time Deliveries", f"{sum(1 for x in df_routes['Status'] if x == 'On Time')}/{len(df_routes)}")

                    st.success("✅ Route simulation complete! Delivery plan generated.")
                else:
                    st.warning("No stores found in this district.")

    with tab3:
        st.subheader("📊 Performance Scorecard")
        st.markdown("Adjust trip parameters below — every metric recalculates live.")

        # NEW: real inputs driving the scorecard instead of hardcoded numbers
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            sc_distance = st.number_input("Total Distance (km)", min_value=10, max_value=1000, value=145, step=5)
        with sc2:
            sc_fuel_efficiency = st.slider("Truck Fuel Efficiency (km/L)", 3.0, 10.0, 5.0, step=0.5)
        with sc3:
            sc_fuel_price = st.number_input("Fuel Price (₹/L)", min_value=80, max_value=150, value=100, step=5)

        sc4, sc5 = st.columns(2)
        with sc4:
            sc_storage_used = st.number_input("Cold Storage Used (kg)", min_value=0, max_value=50000, value=3600, step=100)
        with sc5:
            sc_storage_total = st.number_input("Cold Storage Capacity (kg)", min_value=1000, max_value=50000, value=5000, step=100)

        fuel_used = sc_distance / sc_fuel_efficiency
        total_cost = fuel_used * sc_fuel_price
        utilization = (sc_storage_used / sc_storage_total) * 100 if sc_storage_total else 0
        travel_time_hrs = sc_distance / 45  # assume ~45 km/h avg
        carbon_kg = fuel_used * 2.68  # approx kg CO2 per litre diesel

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("🚛 Total Travel Time", f"{travel_time_hrs:.1f} hrs")
        col2.metric("⛽ Fuel Consumed", f"{fuel_used:.1f} L")
        col3.metric("🏢 Cold Storage Utilization", f"{utilization:.0f}%")
        col4.metric("💰 Total Operational Cost", f"₹ {total_cost:,.0f}")

        st.markdown("---")
        st.subheader("Trip Details")
        trip_data = {
            'Trip ID': ['T-001', 'T-002', 'T-003', 'T-004'],
            'Route': ['Chennai-Vellore', 'Coimbatore-Erode', 'Madurai-Dindigul', 'Salem-Namakkal'],
            'Distance (km)': [145, 98, 67, 112],
        }
        df_trip = pd.DataFrame(trip_data)
        df_trip['Fuel (L)'] = df_trip['Distance (km)'] / sc_fuel_efficiency
        df_trip['Cost (₹)'] = (df_trip['Fuel (L)'] * sc_fuel_price).round(0)
        df_trip['Carbon (kg CO2)'] = (df_trip['Fuel (L)'] * 2.68).round(1)
        st.dataframe(df_trip, use_container_width=True)

        fig = px.bar(
            df_trip, x='Trip ID', y='Carbon (kg CO2)',
            title="Carbon Emissions per Trip", color='Carbon (kg CO2)',
            color_continuous_scale='Greens', text_auto=True
        )
        st.plotly_chart(fig, use_container_width=True)

# ==========================================
# ROLE 3: WAREHOUSE OPERATOR
# ==========================================
elif role == "🏢 Warehouse Operator":
    st.header("🏢 Warehouse Capacity & Rental Management")
    st.markdown("---")

    col1, col2 = st.columns([1, 2])

    with col1:
        wh_ids = data['warehouses']['Warehouse_ID'].tolist()
        selected_wh = st.selectbox("Select Warehouse", wh_ids)
        wh_row = data['warehouses'][data['warehouses']['Warehouse_ID'] == selected_wh].iloc[0]

        st.markdown("---")
        st.subheader("📋 Current Status")
        st.markdown(f"**Name:** {wh_row['Name']}")
        st.markdown(f"**District:** {wh_row['District']}")
        st.markdown(f"**Total Capacity:** {wh_row['Total_Capacity_Kg']:,} kg")
        st.markdown(f"**Available:** {wh_row['Current_Available_Kg']:,} kg")
        st.markdown(f"**Current Rent:** ₹{wh_row['Rental_Rate_Per_Kg']:.2f}/kg")

        util = (1 - (wh_row['Current_Available_Kg'] / wh_row['Total_Capacity_Kg'])) * 100
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=util, title={'text': "Utilization %"},
            domain={'x': [0, 1], 'y': [0, 1]},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#D32F2F" if util > 80 else "#F57C00" if util > 60 else "#2E7D32"},
                'steps': [
                    {'range': [0, 60], 'color': "#C8E6C9"},
                    {'range': [60, 80], 'color': "#FFE0B2"},
                    {'range': [80, 100], 'color': "#FFCDD2"}
                ]
            }
        ))
        fig.update_layout(height=200)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("✏️ Update Warehouse Details")

        new_available = st.slider(
            "📦 Available Capacity (kg)", min_value=0,
            max_value=int(wh_row['Total_Capacity_Kg']), value=int(wh_row['Current_Available_Kg'])
        )
        new_rent = st.number_input(
            "💰 Rental Rate (₹ per kg)", min_value=5.0, max_value=100.0,
            value=float(wh_row['Rental_Rate_Per_Kg']), step=0.5
        )

        if st.button("💾 Update Warehouse", use_container_width=True):
            st.success(f"✅ Warehouse {selected_wh} updated successfully!")
            st.info(f"New Available: {new_available:,} kg | New Rent: ₹{new_rent:.2f}/kg")
            st.balloons()

        st.markdown("---")
        st.subheader("📈 Capacity Trend (Last 7 Days)")
        days = list(range(1, 8))
        capacities = [int(wh_row['Current_Available_Kg']) + random.randint(-200, 200) for _ in range(7)]
        fig = px.line(x=days, y=capacities, labels={'x': 'Day', 'y': 'Available (kg)'}, title="Available Capacity Trend")
        fig.update_layout(height=250)
        st.plotly_chart(fig, use_container_width=True)

# ==========================================
# ROLE 4: POLICYMAKER
# ==========================================
elif role == "🏛️ Policymaker":
    st.header("🏛️ State-Level Analytics Dashboard")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", datetime.now() - timedelta(days=30))
    with col2:
        end_date = st.date_input("End Date", datetime.now())

    # NEW: derive the KPI numbers from the selected date range so the page
    # actually reacts to input instead of showing fixed values.
    span_days = max((end_date - start_date).days, 1)
    rng = np.random.default_rng(seed=span_days)  # deterministic per range so it's stable, not random noise on every rerun
    waste_reduced = int(40 * span_days * rng.uniform(0.9, 1.1))
    carbon_saved = int(28 * span_days * rng.uniform(0.9, 1.1))
    avg_cost = int(43000 + span_days * rng.uniform(-15, 15))
    warehouses_used = min(25, 15 + span_days // 10)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🗑️ Total Food Waste Reduced", f"{waste_reduced:,} kg", delta=f"{rng.integers(5,15)}%")
    col2.metric("🌿 Carbon Savings", f"{carbon_saved:,} kg CO2", delta=f"{rng.integers(3,10)}%")
    col3.metric("📈 Avg Operational Cost", f"₹ {avg_cost:,}/day", delta=f"{rng.uniform(-3,-1):.1f}%")
    col4.metric("🏢 Warehouses Utilized", f"{warehouses_used}/25", delta=f"+{max(0, warehouses_used-21)}")

    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["📊 Monthly Trends", "🗺️ District Performance", "📦 Supply Chain Efficiency"])

    with tab1:
        st.subheader("📈 Monthly Cost & Waste Trends")
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
        # scale trend data using the same span_days seed so it moves with the date filter
        cost_data = [int(42000 + i * 400 + span_days * 20) for i in range(6)]
        waste_data = [max(150, int(320 - i * 15 - span_days)) for i in range(6)]

        fig = go.Figure()
        fig.add_trace(go.Bar(x=months, y=cost_data, name='Operational Cost (₹)', marker_color='#2E7D32', yaxis='y1'))
        fig.add_trace(go.Scatter(x=months, y=waste_data, name='Food Waste (kg)', mode='lines+markers', marker_color='#D32F2F', yaxis='y2'))
        fig.update_layout(
            title="Monthly Cost vs Waste",
            yaxis=dict(title="Cost (₹)", titlefont=dict(color="#2E7D32")),
            yaxis2=dict(title="Waste (kg)", titlefont=dict(color="#D32F2F"), overlaying='y', side='right'),
            legend=dict(x=0.1, y=0.9)
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("🗺️ District-Wise Performance")
        districts = list(data['warehouses']['District'].unique())[:10]
        dist_rng = np.random.default_rng(seed=span_days + 1)
        dist_data = {
            'District': districts,
            'Waste (kg)': [int(dist_rng.integers(50, 300)) for _ in range(len(districts))],
            'Utilization %': [int(dist_rng.integers(40, 95)) for _ in range(len(districts))]
        }
        df_dist = pd.DataFrame(dist_data)

        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(df_dist, x='District', y='Waste (kg)', title="Food Waste by District",
                         color='Waste (kg)', color_continuous_scale='Reds')
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.bar(df_dist, x='District', y='Utilization %', title="Warehouse Utilization by District",
                         color='Utilization %', color_continuous_scale='Greens')
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("⚡ Supply Chain Efficiency Metrics")
        on_time = min(99, 80 + span_days // 3)
        cs_util = min(95, 55 + span_days // 2)
        transport_cost = round(2.5 + span_days * 0.01, 2)
        carbon_eff = round(0.75 - span_days * 0.002, 2)

        metrics = {
            'Metric': ['On-Time Delivery Rate', 'Cold Storage Utilization', 'Average Transport Cost', 'Carbon Efficiency'],
            'Value': [f'{on_time}%', f'{cs_util}%', f'₹{transport_cost}/km', f'{max(0.3, carbon_eff)} kg CO2/km'],
            'Status': [
                '✅ Good' if on_time >= 90 else '🟡 Moderate',
                '✅ Good' if cs_util >= 75 else '🟡 Moderate',
                '✅ Good' if transport_cost <= 3 else '🟡 Needs Improvement',
                '✅ Good' if carbon_eff <= 0.6 else '🟡 Needs Improvement',
            ]
        }
        st.dataframe(pd.DataFrame(metrics), use_container_width=True)
        st.info("💡 **Recommendations:** Increase cold storage capacity in Coimbatore and Salem regions to reduce waste.")

# ==========================================
# ROLE 5: DRIVER
# ==========================================
elif role == "🚛 Driver":
    st.header("🚛 Driver Dashboard - Real-Time Monitoring")
    st.markdown("---")

    col1, col2 = st.columns([1, 2])

    with col1:
        driver_ids = data['drivers']['Driver_ID'].tolist()
        selected_driver = st.selectbox("👤 Select Your Driver ID", driver_ids)
        driver_row = data['drivers'][data['drivers']['Driver_ID'] == selected_driver].iloc[0]

        st.markdown("---")
        st.subheader("📋 Your Details")
        st.markdown(f"**Name:** {driver_row['Name']}")
        st.markdown(f"**Truck:** {driver_row['Assigned_Truck_ID']}")
        st.markdown(f"**Phone:** {driver_row['Phone']}")
        st.markdown(f"**Experience:** {driver_row['Experience_Years']} years")
        st.markdown(f"**Language:** {driver_row['Preferred_Language']}")

        st.markdown("---")
        st.subheader("🚛 Route Details")
        st.markdown("**Next Stop:** Retail_Mart_12 (Coimbatore)")
        st.markdown("**ETA:** 10:30 AM")
        st.markdown("**Stops Remaining:** 3")
        st.markdown("**Estimated Arrival:** 2:15 PM")

        if st.button("🔧 Report Breakdown", use_container_width=True):
            st.error("🚨 Breakdown reported! Logistics Manager notified.")
            st.warning("Emergency rescue team will be dispatched.")

    with col2:
        st.subheader("🌡️ Cargo Temperature Monitor (Simulated)")

        truck_row = data['trucks'][data['trucks']['Truck_ID'] == driver_row['Assigned_Truck_ID']].iloc[0]

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            outside_temp = st.slider("🌡️ Outside Temperature (°C)", 15, 45, 30, key="driver_temp")
        with col_b:
            ac_override = st.selectbox(
                "❄️ AC Setting", ["Use Truck Default", "Low", "Medium", "High"], key="driver_ac"
            )
        with col_c:
            trip_hours = st.slider("⏱️ Trip Duration (hrs)", 1, 12, 6, key="driver_hours")

        effective_ac = truck_row['AC_Setting'] if ac_override == "Use Truck Default" else ac_override
        st.markdown(f"**Effective AC Setting:** {effective_ac} &nbsp;&nbsp; **Truck Type:** {truck_row['Truck_Type']}")

        fault = st.checkbox("⚡ Simulate AC Breakdown", key="driver_fault")

        times, temps = simulate_temperature(outside_temp, effective_ac, hours=trip_hours, fault=fault)
        df_temp = pd.DataFrame({"Time (Hours)": times, "Temperature (°C)": temps})

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_temp['Time (Hours)'], y=df_temp['Temperature (°C)'],
            mode='lines', name='Cargo Temp', line=dict(color='#2E7D32', width=3)
        ))
        fig.add_hrect(y0=8, y1=45, line_width=0, fillcolor="red", opacity=0.15,
                      annotation_text="⚠️ Danger Zone (>8°C)", annotation_position="top left")
        fig.add_hrect(y0=4, y1=8, line_width=0, fillcolor="orange", opacity=0.12,
                      annotation_text="🟡 Caution Zone (4-8°C)", annotation_position="top left")
        fig.add_hrect(y0=0, y1=4, line_width=0, fillcolor="green", opacity=0.1,
                      annotation_text="✅ Safe Zone (0-4°C)", annotation_position="bottom left")
        fig.add_hline(y=8, line_dash="dash", line_color="red", annotation_text="Danger Threshold")
        fig.add_hline(y=4, line_dash="dot", line_color="orange", annotation_text="Caution Threshold")
        fig.update_layout(
            title="In-Transit Cargo Temperature", xaxis_title="Time (Hours)",
            yaxis_title="Temperature (°C)", height=320, hovermode='x unified'
        )
        st.plotly_chart(fig, use_container_width=True)

        max_temp = float(np.max(temps))
        avg_temp = float(np.mean(temps))

        m1, m2 = st.columns(2)
        m1.metric("Peak Temperature", f"{max_temp:.1f} °C")
        m2.metric("Average Temperature", f"{avg_temp:.1f} °C")

        # FIX: three-tier alert that actually distinguishes safe / caution / danger,
        # instead of collapsing almost every case into "danger".
        if fault or max_temp > 8:
            st.error("🚨 WARNING: Cargo temperature exceeding safe limits! Immediate action required.")
            st.warning("📞 Contact Logistics Manager for emergency support.")
        elif max_temp > 4:
            st.warning("🟡 CAUTION: Temperature is in the caution zone. Monitor closely and check AC performance.")
        else:
            st.success("✅ SAFE: Temperature stable within the safe zone. Cargo is safe. Proceed with route.")

        st.subheader("🗺️ Route Progress")
        progress = st.progress(0.35)
        st.markdown("📍 Stop 1 of 4 completed")
        st.markdown("🔄 Currently en route to Stop 2")

# ==========================================
# ROLE 6: WHAT-IF CALCULATOR (NEW)
# ==========================================
else:  # "🧮 What-If Calculator"
    st.header("🧮 What-If Calculator")
    st.markdown("Enter any parameters below to instantly generate spoilage risk, cost, and emission estimates for your project write-up or demo.")
    st.markdown("---")

    tab1, tab2 = st.tabs(["🌡️ Spoilage Risk Calculator", "🚚 Trip Cost & Emissions Calculator"])

    with tab1:
        st.subheader("🌡️ Spoilage Risk — Custom Input")

        crop_options = sorted(data['farmers']['Crop_Type'].unique().tolist()) if 'Crop_Type' in data['farmers'].columns else ["Banana", "Tomato", "Mango"]

        c1, c2, c3 = st.columns(3)
        with c1:
            wc_crop = st.selectbox("Crop Type", crop_options, key="wc_crop")
        with c2:
            wc_temp = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=28.0, step=0.5, key="wc_temp")
        with c3:
            wc_hours = st.number_input("Travel Time (Hours)", min_value=0.0, max_value=72.0, value=5.0, step=0.5, key="wc_hours")

        if st.button("🔍 Calculate Spoilage Risk", use_container_width=True, key="wc_calc_btn"):
            risk = predict_spoilage(wc_crop, wc_temp, wc_hours)
            label, color, icon = risk_bucket(risk)

            r1, r2 = st.columns(2)
            with r1:
                st.markdown(f"### {icon} {label}")
                st.markdown(f"## {risk:.1f}%")
                if risk < 30:
                    st.success("✅ Safe to dispatch")
                elif risk < 60:
                    st.warning("⚡ Dispatch soon")
                else:
                    st.error("🚨 Urgent action needed")
            with r2:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number", value=risk, title={'text': "Spoilage Risk %"},
                    domain={'x': [0, 1], 'y': [0, 1]},
                    gauge={
                        'axis': {'range': [0, 100]}, 'bar': {'color': color},
                        'steps': [
                            {'range': [0, 30], 'color': "#C8E6C9"},
                            {'range': [30, 60], 'color': "#FFE0B2"},
                            {'range': [60, 100], 'color': "#FFCDD2"}
                        ]
                    }
                ))
                fig.update_layout(height=230)
                st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("🚚 Trip Cost & Emissions — Custom Input")

        d1, d2, d3 = st.columns(3)
        with d1:
            tc_distance = st.number_input("Distance (km)", min_value=1.0, max_value=2000.0, value=100.0, step=5.0, key="tc_dist")
        with d2:
            tc_efficiency = st.number_input("Fuel Efficiency (km/L)", min_value=1.0, max_value=20.0, value=5.0, step=0.5, key="tc_eff")
        with d3:
            tc_fuel_price = st.number_input("Fuel Price (₹/L)", min_value=50.0, max_value=200.0, value=100.0, step=1.0, key="tc_price")

        d4, d5 = st.columns(2)
        with d4:
            tc_speed = st.number_input("Average Speed (km/h)", min_value=10.0, max_value=100.0, value=45.0, step=5.0, key="tc_speed")
        with d5:
            tc_load = st.number_input("Load Weight (kg)", min_value=1.0, max_value=20000.0, value=1000.0, step=50.0, key="tc_load")

        if st.button("🔍 Calculate Trip Metrics", use_container_width=True, key="tc_calc_btn"):
            fuel_used = tc_distance / tc_efficiency
            cost = fuel_used * tc_fuel_price
            carbon = fuel_used * 2.68
            travel_hours = tc_distance / tc_speed
            # Guard against division by zero
            cost_per_kg = cost / tc_load if tc_load > 0 else 0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("⛽ Fuel Needed", f"{fuel_used:.1f} L")
            m2.metric("💰 Trip Cost", f"₹ {cost:,.0f}")
            m3.metric("🌿 Carbon Emitted", f"{carbon:.1f} kg CO2")
            m4.metric("⏱️ Travel Time", f"{travel_hours:.1f} hrs")

            st.info(f"📦 Cost per kg transported: ₹{cost_per_kg:.2f}/kg")

    st.markdown("---")
    st.caption("💡 Tip: Use this page to generate sample outputs and screenshots for your project report or presentation.")

# ==========================================
# FOOTER (Same for all roles)
# ==========================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    🌾 Smart Agri Cold Chain Logistics System | Tamil Nadu, India<br>
    Powered by Python, Streamlit, AI &amp; Google OR-Tools
</div>
""", unsafe_allow_html=True)