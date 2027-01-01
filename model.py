import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

# ==========================================
# CREATE MODELS FOLDER
# ==========================================
os.makedirs("models", exist_ok=True)
print("📁 'models/' folder created (or already exists).")

# ==========================================
# 1. RANDOM FOREST - SPOILAGE RISK MODEL
# ==========================================
print("\n🔬 Training Spoilage Risk Model (Random Forest)...")

np.random.seed(42)
n_samples = 5000

# Real crop list from your generated data
crops = ['Mango', 'Banana', 'Tomato', 'Onion', 'Potato', 'Grapes', 'Coconut', 'Turmeric', 'Tapioca', 'Paddy (Rice)']

# Perishability score: 0.9 = dies fast (Grapes), 0.1 = lasts long (Paddy)
perishability = {
    'Mango': 0.9, 'Banana': 0.85, 'Grapes': 0.85, 'Tomato': 0.7, 
    'Potato': 0.5, 'Onion': 0.4, 'Coconut': 0.3, 'Turmeric': 0.2, 
    'Tapioca': 0.4, 'Paddy (Rice)': 0.1
}

X_train = []
y_train = []

for _ in range(n_samples):
    # Simulate realistic variations
    temp = np.random.uniform(2, 18)          # Truck temperature in °C
    hours = np.random.uniform(1, 60)         # Travel hours
    product = np.random.choice(crops)
    
    # Base risk from product type (0 to 100 scale)
    base_risk = perishability[product] * 100
    
    # Risk formula: 35% from temperature, 35% from time, 30% from product nature
    # Add a small random noise to make it realistic
    risk = ((temp / 18) * 35) + ((hours / 60) * 35) + (base_risk * 0.3) + np.random.normal(0, 5)
    
    # Clamp between 0 and 100%
    risk = max(0, min(100, risk))
    
    X_train.append([temp, hours, product])
    y_train.append(risk)

# Convert to DataFrame for encoding
X_df = pd.DataFrame(X_train, columns=['Temperature_C', 'Travel_Hours', 'Product_Type'])

# Encode Product Type (AI only understands numbers)
le_product = LabelEncoder()
X_df['Product_Encoded'] = le_product.fit_transform(X_df['Product_Type'])

# Save the encoder so we can reuse it in app.py
joblib.dump(le_product, "models/label_encoder.pkl")
print("   ✅ Label Encoder saved for product types.")

# Train Random Forest
rf_model = RandomForestRegressor(
    n_estimators=150,     # Number of trees
    random_state=42,
    n_jobs=-1             # Use all CPU cores
)
rf_model.fit(X_df[['Temperature_C', 'Travel_Hours', 'Product_Encoded']], y_train)

# Save the trained model
joblib.dump(rf_model, "models/spoilage_model.pkl")
print("   ✅ Random Forest model saved as 'spoilage_model.pkl'")

# ==========================================
# 2. XGBOOST - DEMAND FORECASTING MODEL
# ==========================================
print("\n📊 Training Demand Forecasting Model (XGBoost)...")

# Load the historical sales data you generated
df_hist = pd.read_csv("data/historical_sales.csv")
df_hist['Date'] = pd.to_datetime(df_hist['Date'])

# Aggregate quantity sold per store per day
df_agg = df_hist.groupby(['Date', 'Store_ID'])['Quantity_Sold'].sum().reset_index()

# Sort to create lag features properly
df_agg = df_agg.sort_values(['Store_ID', 'Date'])

# Create lag features (previous day's sales and 2 days before)
df_agg['Prev_Day_Sales'] = df_agg.groupby('Store_ID')['Quantity_Sold'].shift(1)
df_agg['Prev_2_Day_Sales'] = df_agg.groupby('Store_ID')['Quantity_Sold'].shift(2)

# Day of the week (0=Monday, 6=Sunday)
df_agg['Day_of_Week'] = df_agg['Date'].dt.dayofweek

# Drop rows with NaN (first 2 days of each store have no lag data)
df_agg = df_agg.dropna()

# Encode Store ID
le_store = LabelEncoder()
df_agg['Store_Encoded'] = le_store.fit_transform(df_agg['Store_ID'])

# Save store encoder for app.py
joblib.dump(le_store, "models/store_encoder.pkl")
print("   ✅ Store Encoder saved.")

# Features and Target
features = ['Prev_Day_Sales', 'Prev_2_Day_Sales', 'Day_of_Week', 'Store_Encoded']
X = df_agg[features]
y = df_agg['Quantity_Sold']

# Train XGBoost Regressor
xgb_model = xgb.XGBRegressor(
    n_estimators=120,
    learning_rate=0.08,
    random_state=42,
    n_jobs=-1
)
xgb_model.fit(X, y)

# Save the trained model
joblib.dump(xgb_model, "models/demand_model.pkl")
print("   ✅ XGBoost model saved as 'demand_model.pkl'")

# ==========================================
# 3. VERIFICATION - Print Model Scores
# ==========================================
print("\n📈 Model Performance Summary:")

# Random Forest Score (R-squared)
rf_score = rf_model.score(X_df[['Temperature_C', 'Travel_Hours', 'Product_Encoded']], y_train)
print(f"   • Spoilage Model (Random Forest) R² Score: {rf_score:.3f}")

# XGBoost Score (R-squared)
xgb_score = xgb_model.score(X, y)
print(f"   • Demand Model (XGBoost) R² Score: {xgb_score:.3f}")

print("\n🎉 ALL MODELS TRAINED AND SAVED SUCCESSFULLY!")
print("📁 Check your 'models/' folder. You will find 4 files:")
print("   1. spoilage_model.pkl")
print("   2. demand_model.pkl")
print("   3. label_encoder.pkl")
print("   4. store_encoder.pkl")