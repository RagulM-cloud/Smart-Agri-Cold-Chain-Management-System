import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import random

# --- CONFIGURATION ---
np.random.seed(42)
random.seed(42)
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# --- 1. REAL TAMIL NADU DISTRICT COORDINATES (Headquarters) ---
# I have added 30+ major districts with accurate lat/lng
DISTRICTS = {
    "Chennai": (13.0827, 80.2707),
    "Coimbatore": (11.0168, 76.9558),
    "Madurai": (9.9252, 78.1198),
    "Tiruchirappalli": (10.7905, 78.7047),
    "Salem": (11.6643, 78.1460),
    "Tirunelveli": (8.7139, 77.7567),
    "Vellore": (12.9165, 79.1325),
    "Erode": (11.3410, 77.7172),
    "Thoothukudi": (8.7642, 78.1348),
    "Dindigul": (10.3620, 77.9755),
    "Thanjavur": (10.7870, 79.1378),
    "Kanchipuram": (12.8352, 79.7057),
    "Tiruppur": (11.1085, 77.3411),
    "Namakkal": (11.2180, 78.1646),
    "Krishnagiri": (12.5188, 78.2253),
    "Dharmapuri": (12.1279, 78.1589),
    "Theni": (10.0092, 77.4748),
    "Virudhunagar": (9.5680, 77.9600),
    "Sivaganga": (9.8445, 78.4900),
    "Ramanathapuram": (9.3833, 78.8333),
    "Nagapattinam": (10.7649, 79.8428),
    "Tiruvarur": (10.7729, 79.6369),
    "Karur": (10.9527, 78.0812),
    "Perambalur": (11.2354, 78.8844),
    "Cuddalore": (11.7441, 79.7645),
    "Villupuram": (11.9393, 79.4977),
    "Ranipet": (12.9582, 79.3294),
    "Tirupathur": (12.4942, 78.5623),
    "Tenkasi": (8.9580, 77.3093),
    "Kanyakumari": (8.0883, 77.5385),
    "Nilgiris": (11.4102, 76.6950),  # Ooty
    "Ariyalur": (11.1395, 79.0752),
}
district_names = list(DISTRICTS.keys())

# --- 2. REAL CROP TO DISTRICT MAPPING (as per TN agriculture) ---
CROP_MAPPING = {
    "Mango": ["Krishnagiri", "Dharmapuri", "Theni", "Vellore", "Tirupathur"],
    "Banana": ["Tiruchirappalli", "Thoothukudi", "Kanyakumari", "Erode", "Coimbatore"],
    "Grapes": ["Theni", "Dindigul", "Coimbatore", "Madurai"],
    "Tomato": ["Salem", "Dharmapuri", "Krishnagiri", "Nilgiris"],
    "Onion": ["Coimbatore", "Erode", "Namakkal", "Tiruppur"],
    "Potato": ["Nilgiris", "Dindigul"],
    "Tapioca": ["Salem", "Namakkal", "Thoothukudi"],
    "Turmeric": ["Erode", "Salem", "Virudhunagar"],
    "Coconut": ["Coimbatore", "Tiruppur", "Thanjavur", "Kanchipuram"],
    "Paddy (Rice)": ["Thanjavur", "Tiruvarur", "Nagapattinam", "Cuddalore"],
}
all_crops = list(CROP_MAPPING.keys())

# --- 3. HELPER TO GET RANDOM COORDINATE WITH OFFSET ---
def random_coord(base_lat, base_lon, offset=0.05):
    return base_lat + np.random.uniform(-offset, offset), base_lon + np.random.uniform(-offset, offset)

# ==========================================
# FILE 1: FARMERS (80+ Farmers)
# ==========================================
farmers = []
for i in range(1, 81):
    # Pick a crop, then pick a district from its mapping
    crop = random.choice(all_crops)
    possible_dists = CROP_MAPPING[crop]
    district = random.choice(possible_dists)
    base_lat, base_lon = DISTRICTS[district]
    lat, lon = random_coord(base_lat, base_lon, 0.06)
    
    farmers.append({
        "Farmer_ID": f"FARM_{i:03d}",
        "Name": f"Farmer_{i}",
        "District": district,
        "Latitude": lat,
        "Longitude": lon,
        "Crop_Type": crop,
        "Harvest_Qty_Kg": np.random.randint(300, 6000),
        "Harvest_Time": (datetime.now() - timedelta(days=np.random.randint(0, 5))).strftime("%Y-%m-%d %H:%M:%S")
    })
df_farmers = pd.DataFrame(farmers)
df_farmers.to_csv(os.path.join(DATA_DIR, "farmers.csv"), index=False)
print(f"✅ Generated {len(df_farmers)} Farmers")

# ==========================================
# FILE 2: WAREHOUSES / COLD STORAGES (25 Warehouses)
# ==========================================
warehouses = []
# Major cold storage hubs (concentrate in big cities)
hub_districts = ["Chennai", "Coimbatore", "Madurai", "Tiruchirappalli", "Salem", "Erode", "Thoothukudi", "Krishnagiri"]
for i in range(1, 26):
    district = random.choice(hub_districts if i < 20 else district_names)
    base_lat, base_lon = DISTRICTS[district]
    lat, lon = random_coord(base_lat, base_lon, 0.03)
    total_cap = np.random.randint(5000, 25000)  # 5 to 25 Metric Tons
    warehouses.append({
        "Warehouse_ID": f"WH_{i:03d}",
        "Name": f"{district} ColdStore {i}",
        "District": district,
        "Latitude": lat,
        "Longitude": lon,
        "Total_Capacity_Kg": total_cap,
        "Current_Available_Kg": np.random.randint(500, total_cap),
        "Rental_Rate_Per_Kg": round(np.random.uniform(12, 50), 2),  # ₹/kg
    })
df_warehouses = pd.DataFrame(warehouses)
df_warehouses.to_csv(os.path.join(DATA_DIR, "warehouses.csv"), index=False)
print(f"✅ Generated {len(df_warehouses)} Warehouses")

# ==========================================
# FILE 3: RETAIL STORES (50 Stores)
# ==========================================
stores = []
for i in range(1, 51):
    district = random.choice(district_names)
    base_lat, base_lon = DISTRICTS[district]
    lat, lon = random_coord(base_lat, base_lon, 0.04)
    stores.append({
        "Store_ID": f"STR_{i:03d}",
        "Name": f"Retail_Mart_{i}",
        "District": district,
        "Latitude": lat,
        "Longitude": lon,
        "Daily_Avg_Demand_Kg": np.random.randint(150, 2000),
        "Delivery_Deadline_Hour": random.choice([7, 8, 9, 10, 11, 12]),
        "Store_Type": random.choice(["Supermarket", "Local Grocery", "Wholesale Outlet"])
    })
df_stores = pd.DataFrame(stores)
df_stores.to_csv(os.path.join(DATA_DIR, "retail_stores.csv"), index=False)
print(f"✅ Generated {len(df_stores)} Retail Stores")

# ==========================================
# FILE 4: HISTORICAL SALES (90 Days x 50 Stores = 4,500 rows)
# ==========================================
historical = []
start_date = datetime.now() - timedelta(days=90)
product_list = ["Mango", "Banana", "Tomato", "Onion", "Potato", "Grapes", "Coconut", "Turmeric"]

for i in range(1, 51):
    store_id = f"STR_{i:03d}"
    # Each store has a base demand
    base_demand = np.random.randint(150, 1500)
    for day in range(90):
        date = (start_date + timedelta(days=day))
        date_str = date.strftime("%Y-%m-%d")
        weekday = date.weekday()  # 0=Monday, 6=Sunday
        
        # Weekly seasonality (Weekends +20%, Wednesdays -10%)
        multiplier = 1.0
        if weekday >= 5:  # Sat/Sun
            multiplier = 1.25
        elif weekday == 2:  # Wednesday
            multiplier = 0.9
        
        # Random festival spike (e.g., around day 45)
        if 40 <= day <= 50:
            multiplier *= 1.4
        
        qty = int(base_demand * multiplier * np.random.uniform(0.8, 1.2))
        historical.append({
            "Date": date_str,
            "Store_ID": store_id,
            "Product_Type": random.choice(product_list),
            "Quantity_Sold": qty
        })
df_historical = pd.DataFrame(historical)
df_historical.to_csv(os.path.join(DATA_DIR, "historical_sales.csv"), index=False)
print(f"✅ Generated {len(df_historical)} Historical Sales Records")

# ==========================================
# FILE 5: TRUCK FLEET (20 Trucks)
# ==========================================
trucks = []
for i in range(1, 21):
    ac_level = random.choice(["Low", "Medium", "High"])
    # Map AC to fuel efficiency (Higher AC = lower fuel efficiency)
    eff_map = {"Low": 6.5, "Medium": 5.5, "High": 4.5}
    trucks.append({
        "Truck_ID": f"TRK_{i:03d}",
        "Capacity_Kg": random.choice([3000, 5000, 8000, 10000]),
        "AC_Setting": ac_level,
        "Fuel_Efficiency_kmpl": round(np.random.normal(eff_map[ac_level], 0.5), 1),
        "Current_District": random.choice(district_names),
        "Truck_Type": random.choice(["Refrigerated", "Insulated"])
    })
df_trucks = pd.DataFrame(trucks)
df_trucks.to_csv(os.path.join(DATA_DIR, "truck_fleet.csv"), index=False)
print(f"✅ Generated {len(df_trucks)} Trucks")

# ==========================================
# FILE 6: DRIVERS (20 Drivers)
# ==========================================
drivers = []
for i in range(1, 21):
    drivers.append({
        "Driver_ID": f"DRV_{i:03d}",
        "Name": f"Driver_{i}",
        "Assigned_Truck_ID": f"TRK_{i:03d}",
        "Phone": f"9{random.randint(6000000000, 9999999999)}",
        "Experience_Years": random.randint(2, 20),
        "Preferred_Language": random.choice(["Tamil", "English", "Telugu"])
    })
df_drivers = pd.DataFrame(drivers)
df_drivers.to_csv(os.path.join(DATA_DIR, "drivers.csv"), index=False)
print(f"✅ Generated {len(df_drivers)} Drivers")

print("\n🎉 ALL DATA GENERATION COMPLETE! Your 'data/' folder now contains enterprise-level Tamil Nadu cold-chain datasets.")