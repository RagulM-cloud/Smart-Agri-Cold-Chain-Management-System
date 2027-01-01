import joblib
import os
import pandas as pd
import numpy as np

MODELS_DIR = "models"

# Cache the model loading
_model_cache = {}

def load_model(model_name):
    """Load a model from the models folder with caching."""
    if model_name not in _model_cache:
        path = os.path.join(MODELS_DIR, model_name)
        _model_cache[model_name] = joblib.load(path)
    return _model_cache[model_name]


def predict_spoilage_risk(product_type, temperature_c, travel_hours):
    """
    Predict spoilage risk percentage using the Random Forest model.
    
    Args:
        product_type (str): e.g., 'Mango', 'Banana'
        temperature_c (float): Current/avg truck temperature
        travel_hours (float): Estimated travel time in hours
    
    Returns:
        float: Risk percentage (0-100)
    """
    # Load models
    rf_model = load_model("spoilage_model.pkl")
    le_product = load_model("label_encoder.pkl")
    
    # Encode product
    try:
        product_encoded = le_product.transform([product_type])[0]
    except ValueError:
        # If product not seen during training, use fallback
        product_encoded = 0
    
    # Predict
    features = np.array([[temperature_c, travel_hours, product_encoded]])
    risk = rf_model.predict(features)[0]
    
    # Clamp to 0-100
    return max(0, min(100, float(risk)))


def predict_demand(store_id, date=None):
    """
    Predict next-day demand for a given store using XGBoost.
    
    Args:
        store_id (str): e.g., 'STR_001'
        date (datetime, optional): Prediction date. If None, uses tomorrow.
    
    Returns:
        float: Predicted demand in kg
    """
    from datetime import datetime, timedelta
    
    # Load models
    xgb_model = load_model("demand_model.pkl")
    le_store = load_model("store_encoder.pkl")
    
    # If no date provided, assume tomorrow
    if date is None:
        date = datetime.now() + timedelta(days=1)
    
    # We need previous 2 days of sales for lag features.
    # Since we don't have real-time data, we'll fall back to average demand.
    # In production, you'd query a database for actual previous sales.
    # For simulation, we'll use the store's daily average demand from CSV.
    from .data_loader import load_stores
    stores_df = load_stores()
    store_row = stores_df[stores_df['Store_ID'] == store_id]
    if len(store_row) == 0:
        return 500  # Fallback
    
    avg_demand = float(store_row.iloc[0]['Daily_Avg_Demand_Kg'])
    
    # For simulation purposes, add some variation based on day of week
    day_of_week = date.weekday()  # 0=Monday
    weekend_factor = 1.25 if day_of_week >= 5 else 1.0
    
    # Encode store
    try:
        store_encoded = le_store.transform([store_id])[0]
    except ValueError:
        store_encoded = 0
    
    # Use lag features: assume previous day sales are 10% below/above avg
    # This is a simulation. In real life, you'd have actual lag values.
    prev_day = avg_demand * np.random.uniform(0.9, 1.1)
    prev_2_day = avg_demand * np.random.uniform(0.85, 1.15)
    
    features = np.array([[prev_day, prev_2_day, day_of_week, store_encoded]])
    prediction = xgb_model.predict(features)[0]
    
    # Apply weekend factor and clamp
    prediction = prediction * weekend_factor
    return max(50, float(prediction))


def predict_spoilage_percentage_batch(df):
    """
    Predict spoilage risk for multiple products in a DataFrame.
    
    Args:
        df: DataFrame with columns ['Product_Type', 'Temperature_C', 'Travel_Hours']
    
    Returns:
        Series: Predicted risk percentages
    """
    rf_model = load_model("spoilage_model.pkl")
    le_product = load_model("label_encoder.pkl")
    
    def encode_product(p):
        try:
            return le_product.transform([p])[0]
        except:
            return 0
    
    df_copy = df.copy()
    df_copy['Product_Encoded'] = df_copy['Product_Type'].apply(encode_product)
    
    features = df_copy[['Temperature_C', 'Travel_Hours', 'Product_Encoded']].values
    risks = rf_model.predict(features)
    return pd.Series(np.clip(risks, 0, 100))