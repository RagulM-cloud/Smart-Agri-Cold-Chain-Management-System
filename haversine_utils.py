import pandas as pd
import numpy as np
from math import radians, sin, cos, sqrt, atan2

def haversine(lat1, lon1, lat2, lon2):
    """
    Calculate the great-circle distance between two points on Earth.
    Returns distance in kilometers.
    """
    R = 6371.0  # Earth's radius in km
    
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    
    return R * c


def find_nearest_warehouses(truck_lat, truck_lon, warehouses_df, k=5):
    """
    Find the nearest k warehouses to a given truck location.
    
    Args:
        truck_lat (float): Truck's latitude
        truck_lon (float): Truck's longitude
        warehouses_df (DataFrame): Warehouse data with 'Latitude', 'Longitude' columns
        k (int): Number of nearest facilities to return
    
    Returns:
        DataFrame: Top k warehouses with an added 'Distance_km' column
    """
    if warehouses_df.empty:
        return pd.DataFrame()
    
    # Calculate distance for each warehouse
    distances = warehouses_df.apply(
        lambda row: haversine(truck_lat, truck_lon, row['Latitude'], row['Longitude']),
        axis=1
    )
    
    # Add distance column and sort
    result = warehouses_df.copy()
    result['Distance_km'] = distances
    result = result.sort_values('Distance_km').head(k)
    
    return result


def format_warehouse_popup(row):
    """
    Create an HTML popup string for a warehouse on a map.
    """
    html = f"""
    <div style="font-family: Arial; font-size: 12px;">
        <b>🏢 {row['Name']}</b><br>
        <b>📏 Distance:</b> {row['Distance_km']:.1f} km<br>
        <b>📦 Available:</b> {row['Current_Available_Kg']:,} kg<br>
        <b>💰 Rent:</b> ₹{row['Rental_Rate_Per_Kg']:.2f}/kg<br>
        <b>📍 District:</b> {row['District']}
    </div>
    """
    return html