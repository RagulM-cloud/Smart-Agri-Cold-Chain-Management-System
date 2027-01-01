import numpy as np
import pandas as pd

def simulate_temperature(outside_temp, ac_setting, hours, fault=False):
    """
    Generates a realistic temperature time-series for a truck trip.
    
    Args:
        outside_temp (float): Outside temperature in °C (25-45)
        ac_setting (int): 1=Low, 2=Medium, 3=High
        hours (float): Total travel hours
        fault (bool): Whether AC has broken down
    
    Returns:
        tuple: (times, temperatures) both as lists of length ~50
    """
    num_points = 50
    times = np.linspace(0, hours, num=num_points)
    
    # Map AC setting to cooling power (how many degrees below outside)
    # Low = 3°C below, Medium = 6°C below, High = 10°C below
    cooling_power = {1: 3, 2: 6, 3: 10}
    target_temp = outside_temp - cooling_power.get(ac_setting, 6)
    
    # Clamp target to realistic range (2°C to 15°C)
    target_temp = np.clip(target_temp, 2, 15)
    
    if fault:
        # AC Fault: Temperature rises exponentially towards outside_temp
        # Start at target_temp, but gradually increase to outside_temp - 2
        final_temp = outside_temp - 2
        temps = target_temp + (final_temp - target_temp) * (times / hours)
        # Add random noise
        noise = np.random.normal(0, 0.5, size=num_points)
        temps = temps + noise
    else:
        # Normal operation: Stable at target_temp with small fluctuations
        base_temp = target_temp + np.random.normal(0, 0.3, size=num_points)
        # Slight rise over time due to door openings or heat ingress
        rise_factor = 0.02 * hours  # 2% increase per hour
        temps = base_temp * (1 + rise_factor * (times / hours))
    
    # Clamp to realistic bounds
    temps = np.clip(temps, 0, 45)
    
    return times.tolist(), temps.tolist()


def get_danger_threshold(product_type):
    """
    Returns the danger temperature threshold for a given product.
    """
    thresholds = {
        'Mango': 10, 'Banana': 12, 'Tomato': 8, 'Onion': 10,
        'Potato': 12, 'Grapes': 8, 'Coconut': 15, 'Turmeric': 15,
        'Tapioca': 10, 'Paddy (Rice)': 18
    }
    return thresholds.get(product_type, 10)


def get_recommended_dispatch_time(product_type, outside_temp):
    """
    Suggests a dispatch time window based on product and weather.
    """
    base_hours = {
        'Mango': 6, 'Banana': 8, 'Tomato': 4, 'Onion': 10,
        'Potato': 12, 'Grapes': 4, 'Coconut': 24, 'Turmeric': 48,
        'Tapioca': 10, 'Paddy (Rice)': 72
    }
    base = base_hours.get(product_type, 8)
    # Reduce time if outside_temp is high
    if outside_temp > 35:
        base = base * 0.6
    elif outside_temp > 30:
        base = base * 0.8
    return max(1, int(base))