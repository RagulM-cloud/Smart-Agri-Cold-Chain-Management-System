import pandas as pd
import numpy as np

# Constants
CO2_PER_LITER = 2.68  # kg CO2 per liter of diesel
COST_PER_KM = 15.0    # ₹ per km (includes fuel, maintenance, driver salary)
AVG_SPEED_KMPH = 40.0

def calculate_trip_metrics(distance_km, fuel_efficiency_kmpl):
    """
    Calculate fuel, cost, carbon, and time for a single trip.
    
    Args:
        distance_km (float): Total distance in km
        fuel_efficiency_kmpl (float): Truck fuel efficiency (km per liter)
    
    Returns:
        dict: Metrics dictionary
    """
    fuel_liters = distance_km / fuel_efficiency_kmpl if fuel_efficiency_kmpl > 0 else 0
    cost_rs = distance_km * COST_PER_KM
    carbon_kg = fuel_liters * CO2_PER_LITER
    time_hours = distance_km / AVG_SPEED_KMPH
    
    return {
        'distance_km': round(distance_km, 1),
        'fuel_liters': round(fuel_liters, 1),
        'cost_rs': round(cost_rs, 0),
        'carbon_kg': round(carbon_kg, 1),
        'time_hours': round(time_hours, 1)
    }


def calculate_warehouse_utilization(warehouses_df):
    """
    Calculate utilization percentage for each warehouse.
    
    Returns:
        DataFrame: Original with added 'Utilization_%' column
    """
    df = warehouses_df.copy()
    df['Utilization_%'] = (
        (df['Total_Capacity_Kg'] - df['Current_Available_Kg']) / df['Total_Capacity_Kg']
    ) * 100
    df['Utilization_%'] = df['Utilization_%'].clip(0, 100).round(1)
    return df


def calculate_summary_scorecard(routes_summary, warehouses_df, trucks_df):
    """
    Generate a complete performance scorecard.
    
    Args:
        routes_summary (dict): Output from optimization_vrp.calculate_route_metrics
        warehouses_df (DataFrame): Warehouse data
        trucks_df (DataFrame): Truck fleet data
    
    Returns:
        dict: Complete scorecard with all metrics
    """
    # Calculate warehouse utilization
    util_df = calculate_warehouse_utilization(warehouses_df)
    avg_utilization = util_df['Utilization_%'].mean()
    
    # Calculate total capacity and utilization
    total_capacity = warehouses_df['Total_Capacity_Kg'].sum()
    total_available = warehouses_df['Current_Available_Kg'].sum()
    total_used = total_capacity - total_available
    
    # Carbon savings: assume baseline without optimization would use 30% more fuel
    baseline_fuel = routes_summary['total_fuel_liters'] * 1.3
    carbon_savings = (baseline_fuel - routes_summary['total_fuel_liters']) * CO2_PER_LITER
    
    # Food waste reduction: assume baseline waste would be 15% of total harvest
    # This is estimated - in real system, you'd use actual spoilage data
    total_harvest = 0  # Would need farmer data
    # Since we don't have total harvest here, we'll estimate from routes
    estimated_food_saved = routes_summary['total_distance_km'] * 0.5  # Placeholder
    
    # Build scorecard
    scorecard = {
        'total_distance_km': routes_summary['total_distance_km'],
        'total_fuel_liters': routes_summary['total_fuel_liters'],
        'total_cost_rs': routes_summary['total_cost_rs'],
        'total_carbon_kg': routes_summary['total_carbon_kg'],
        'total_time_hours': routes_summary['total_time_hours'],
        'num_vehicles_used': routes_summary['num_vehicles_used'],
        'avg_warehouse_utilization_%': round(avg_utilization, 1),
        'total_capacity_kg': total_capacity,
        'total_used_capacity_kg': total_used,
        'carbon_savings_kg': round(carbon_savings, 1),
        'food_waste_reduction_kg': round(estimated_food_saved, 1),
        'estimated_spoilage_saved_%': round(
            (1 - (routes_summary['total_time_hours'] / (routes_summary['total_time_hours'] + 10))) * 20,
            1
        ),
        'efficiency_score': round(
            routes_summary['total_distance_km'] / (routes_summary['num_vehicles_used'] + 0.01),
            1
        )
    }
    
    return scorecard


def format_scorecard_for_display(scorecard):
    """
    Format the scorecard into a friendly display dictionary for Streamlit.
    """
    display = {
        '🚛 Total Travel Time': f"{scorecard['total_time_hours']:.1f} hrs",
        '⛽ Fuel Consumed': f"{scorecard['total_fuel_liters']:.1f} L",
        '🏢 Cold Storage Utilization': f"{scorecard['avg_warehouse_utilization_%']:.1f}%",
        '💰 Total Operational Cost': f"₹ {scorecard['total_cost_rs']:,}",
        '🌍 Carbon Emissions': f"{scorecard['total_carbon_kg']:.1f} kg CO2",
        '🚚 Vehicles Used': f"{scorecard['num_vehicles_used']}",
        '🌿 Carbon Savings': f"{scorecard['carbon_savings_kg']:.1f} kg CO2",
        '🗑️ Food Waste Reduced': f"{scorecard['food_waste_reduction_kg']:.1f} kg",
        '📊 Efficiency Score': f"{scorecard['efficiency_score']:.1f} km/vehicle"
    }
    return display