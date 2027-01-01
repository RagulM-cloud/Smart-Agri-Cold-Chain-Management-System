import folium
from folium import plugins
import pandas as pd
from .haversine_utils import format_warehouse_popup

def create_base_map(center_lat, center_lon, zoom_start=9):
    """Create a base Folium map with Tamil Nadu style."""
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles='OpenStreetMap',
        control_scale=True
    )
    return m


def create_route_map(routes, farmers_df, stores_df):
    """
    Create a map showing all optimized routes.
    
    Args:
        routes (dict): {truck_id: [list of node indices]}
        farmers_df (DataFrame): Farmers data with Lat/Lon
        stores_df (DataFrame): Stores data with Lat/Lon
    
    Returns:
        folium.Map: Interactive map
    """
    # Get center point (average of all farmers and stores)
    all_lats = list(farmers_df['Latitude']) + list(stores_df['Latitude'])
    all_lons = list(farmers_df['Longitude']) + list(stores_df['Longitude'])
    center_lat = sum(all_lats) / len(all_lats)
    center_lon = sum(all_lons) / len(all_lons)
    
    m = create_base_map(center_lat, center_lon, zoom_start=8)
    
    # Combine all points
    all_points = []
    for _, row in farmers_df.iterrows():
        all_points.append((row['Latitude'], row['Longitude'], 'Farm', row['Farmer_ID']))
    for _, row in stores_df.iterrows():
        all_points.append((row['Latitude'], row['Longitude'], 'Store', row['Store_ID']))
    
    # Color palette for routes
    colors = ['red', 'blue', 'green', 'purple', 'orange', 'darkred', 'lightred', 'beige']
    
    # Plot routes
    for idx, (truck_id, route_nodes) in enumerate(routes.items()):
        color = colors[idx % len(colors)]
        
        # Get coordinates for this route
        route_coords = []
        for node in route_nodes:
            if node < len(farmers_df):
                row = farmers_df.iloc[node]
            else:
                store_idx = node - len(farmers_df)
                row = stores_df.iloc[store_idx]
            route_coords.append((row['Latitude'], row['Longitude']))
        
        # Draw the route line
        folium.PolyLine(
            route_coords,
            color=color,
            weight=4,
            opacity=0.7,
            popup=f"Truck: {truck_id}"
        ).add_to(m)
        
        # Add markers for each stop
        for i, (lat, lon) in enumerate(route_coords):
            if i == 0:
                icon = folium.Icon(color='green', icon='play', prefix='fa')
            elif i == len(route_coords) - 1:
                icon = folium.Icon(color='red', icon='stop', prefix='fa')
            else:
                icon = folium.Icon(color='blue', icon='circle', prefix='fa')
            
            folium.Marker(
                [lat, lon],
                icon=icon,
                popup=f"Stop {i+1}"
            ).add_to(m)
    
    return m


def create_emergency_map(truck_lat, truck_lon, nearest_warehouses, truck_id="TRK_001"):
    """
    Create an emergency map with 1 Red Pin (stuck truck) and 5 Green Pins (nearest warehouses).
    
    Args:
        truck_lat (float): Stuck truck latitude
        truck_lon (float): Stuck truck longitude
        nearest_warehouses (DataFrame): Top 5 nearest warehouses
        truck_id (str): Truck identifier
    
    Returns:
        folium.Map: Interactive map
    """
    m = create_base_map(truck_lat, truck_lon, zoom_start=11)
    
    # Add stuck truck (Red Pin)
    folium.Marker(
        [truck_lat, truck_lon],
        popup=f"🚛 Broken Truck: {truck_id}",
        icon=folium.Icon(color='red', icon='truck', prefix='fa'),
        tooltip="🚨 Stuck Truck"
    ).add_to(m)
    
    # Add nearest warehouses (Green Pins)
    for _, row in nearest_warehouses.iterrows():
        popup_html = format_warehouse_popup(row)
        folium.Marker(
            [row['Latitude'], row['Longitude']],
            popup=folium.Popup(popup_html, max_width=250),
            icon=folium.Icon(color='green', icon='warehouse', prefix='fa'),
            tooltip=f"{row['Name']} - {row['Distance_km']:.1f} km"
        ).add_to(m)
    
    # Draw circles showing distance ranges
    for dist in [20, 50, 100]:
        folium.Circle(
            radius=dist * 1000,  # meters
            center=[truck_lat, truck_lon],
            color='gray',
            fill=False,
            weight=1,
            opacity=0.3,
            popup=f"{dist} km radius"
        ).add_to(m)
    
    # Add fullscreen button
    plugins.Fullscreen().add_to(m)
    
    return m


def add_cluster_markers(m, points_df, point_type="Farm", icon_color="blue"):
    """
    Add clustered markers to a map (for large datasets).
    """
    from folium import plugins
    
    locations = points_df[['Latitude', 'Longitude']].values.tolist()
    popups = points_df.apply(
        lambda row: f"{point_type}: {row.iloc[0]}", 
        axis=1
    ).tolist()
    
    marker_cluster = plugins.MarkerCluster().add_to(m)
    
    for loc, popup in zip(locations, popups):
        folium.Marker(
            location=loc,
            popup=popup,
            icon=folium.Icon(color=icon_color, icon='info-sign')
        ).add_to(marker_cluster)
    
    return m