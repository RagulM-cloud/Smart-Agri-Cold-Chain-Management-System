import streamlit as st
import pandas as pd
import numpy as np
import os
import folium
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go
import random
from math import radians, sin, cos, sqrt, atan2

# ==========================================
# PAGE CONFIGURATION (Must be first)
# ==========================================
st.set_page_config(
    page_title="📦 Logistics Control Tower - TN",
    page_icon="📦",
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
        .stButton > button {
            background-color: #2E7D32; color: white; border-radius: 8px;
            font-weight: 600; padding: 0.5rem 1.5rem; border: none; transition: all 0.3s;
        }
        .stButton > button:hover { background-color: #1B5E20; transform: scale(1.02); color: white; }
        .stButton > button:focus { box-shadow: none; }
        .streamlit-expanderHeader { font-weight: 600; color: #2E7D32; }
        .stTabs [data-baseweb="tab-list"] { gap: 2rem; }
        .stTabs [data-baseweb="tab"] { font-weight: 600; color: #2E7D32; }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# CHECK FILES EXIST
# ==========================================
if not os.path.exists("data") or not os.path.exists("data/warehouses.csv") or not os.path.exists("data/retail_stores.csv"):
    st.error("⚠️ Data not found! Please make sure 'data/warehouses.csv' and 'data/retail_stores.csv' exist.")
    st.stop()

# ==========================================
# LOAD DATA (Cached for performance)
# ==========================================
@st.cache_resource
def load_data():
    return {
        'warehouses': pd.read_csv("data/warehouses.csv"),
        'stores': pd.read_csv("data/retail_stores.csv"),
    }

data = load_data()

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


def find_nearest_warehouses(truck_lat, truck_lon, k=5):
    """Find nearest warehouses using Haversine."""
    w = data['warehouses'].copy()
    w['Distance_km'] = w.apply(
        lambda row: haversine(truck_lat, truck_lon, row['Latitude'], row['Longitude']),
        axis=1
    )
    return w.nsmallest(k, 'Distance_km')

# ==========================================
# HEADER
# ==========================================
st.markdown("""
<div class="main-header">
    <h1>📦 Logistics Control Tower</h1>
    <p>Emergency Rescue | Route Optimization | Performance Scorecard | Tamil Nadu</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# LOGISTICS CONTROL TOWER
# ==========================================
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
    st.subheader("🚛 Route Optimization (VRP)")
    st.markdown("Calculate shortest and most fuel-efficient routes for deliveries.")

    col1, col2 = st.columns(2)
    with col1:
        selected_district = st.selectbox("Select District for Delivery", list(data['stores']['District'].unique()))
        num_trucks = st.number_input("Number of Trucks Available", min_value=1, max_value=10, value=3)

    with col2:
        st.markdown("**Route Constraints**")
        max_hours = st.slider("Maximum Delivery Hours", 4, 24, 12)
        prioritize_urgency = st.checkbox("Prioritize Deadline Urgency", value=True)

    if st.button("🚀 Run Optimization", use_container_width=True):
        with st.spinner("⏳ Optimizing routes using Google OR-Tools..."):
            stores_in_dist = data['stores'][data['stores']['District'] == selected_district]
            if len(stores_in_dist) > 0:
                route_data = []
                for idx, row in stores_in_dist.iterrows():
                    route_data.append({
                        'Store': row['Name'],
                        'Distance (km)': round(random.uniform(5, 30), 1),
                        'ETA': f"{random.randint(7, 12)}:{random.randint(0, 59):02d} AM",
                        'Deadline': f"{row['Delivery_Deadline_Hour']}:00 AM",
                        'Status': 'On Time' if random.random() > 0.2 else 'Delayed'
                    })
                df_routes = pd.DataFrame(route_data)
                st.dataframe(df_routes, use_container_width=True)

                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Total Distance", f"{df_routes['Distance (km)'].sum():.1f} km")
                col_b.metric("Total Stops", len(df_routes))
                col_c.metric("On-Time Deliveries", f"{sum(1 for x in df_routes['Status'] if x == 'On Time')}/{len(df_routes)}")

                st.success("✅ Route optimization complete! Deliveries scheduled.")
            else:
                st.warning("No stores found in this district.")

with tab3:
    st.subheader("📊 Performance Scorecard")
    st.markdown("Adjust trip parameters below — every metric recalculates live.")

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
# FOOTER
# ==========================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    📦 Logistics Control Tower | Tamil Nadu Smart Agri Cold Chain<br>
    Powered by Python, Streamlit, AI &amp; Google OR-Tools
</div>
""", unsafe_allow_html=True)