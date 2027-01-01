import numpy as np
import pandas as pd
from math import radians, sin, cos, sqrt, atan2
from ortools.constraint_solver import routing_enums_pb2, pywrapcp

def haversine(lat1, lon1, lat2, lon2):
    """Calculate distance in km between two coordinates."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c


def build_distance_matrix(pickup_points, delivery_points):
    """
    Builds a distance matrix between all points (farmers + stores).
    Format: 0..n-1 = Farmers, n..n+m-1 = Stores
    """
    all_points = pickup_points + delivery_points
    n = len(all_points)
    matrix = np.zeros((n, n))
    for i in range(n):
        lat1, lon1 = all_points[i]
        for j in range(n):
            lat2, lon2 = all_points[j]
            matrix[i][j] = haversine(lat1, lon1, lat2, lon2)
    return matrix


def solve_vrp(farmers_df, stores_df, trucks_df, distance_matrix):
    """
    Solves the VRP using OR-Tools with time windows and capacity constraints.
    
    Returns:
        dict: {truck_id: [list of stop indices in order]}
    """
    num_vehicles = len(trucks_df)
    num_farmers = len(farmers_df)
    num_stores = len(stores_df)
    total_nodes = num_farmers + num_stores
    
    # Vehicle capacities
    capacities = trucks_df['Capacity_Kg'].tolist()
    
    # Time windows for stores (deadline in minutes from start)
    # Assume start at 6:00 AM (0 minutes), deadline is given in hours
    time_windows = []
    for i in range(num_farmers):
        time_windows.append((0, 720))  # Farmers: available all day
    for idx, row in stores_df.iterrows():
        deadline_minutes = row['Delivery_Deadline_Hour'] * 60
        time_windows.append((0, deadline_minutes))
    
    # Create the OR-Tools model
    manager = pywrapcp.RoutingIndexManager(
        len(distance_matrix), num_vehicles, list(range(num_farmers))
    )
    routing = pywrapcp.RoutingModel(manager)
    
    # Distance callback
    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(distance_matrix[from_node][to_node] * 1000)  # Convert to meters
    
    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
    
    # Capacity constraint
    def capacity_callback(from_index):
        from_node = manager.IndexToNode(from_index)
        if from_node < num_farmers:
            # Farmers supply positive capacity (pickup)
            return int(farmers_df.iloc[from_node]['Harvest_Qty_Kg'])
        else:
            # Stores demand is negative (delivery)
            store_idx = from_node - num_farmers
            return -int(stores_df.iloc[store_idx]['Daily_Avg_Demand_Kg'])
    
    capacity_callback_index = routing.RegisterUnaryTransitCallback(capacity_callback)
    routing.AddDimensionWithVehicleCapacity(
        capacity_callback_index,
        0,  # null capacity slack
        capacities,  # vehicle maximum capacities
        True,  # start cumul to zero
        'Capacity'
    )
    
    # Time constraint (delivery deadlines)
    def time_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        # Travel time in minutes (assume avg speed 40 km/h)
        travel_time = int((distance_matrix[from_node][to_node] / 40) * 60)
        return travel_time
    
    time_callback_index = routing.RegisterTransitCallback(time_callback)
    routing.AddDimension(
        time_callback_index,
        30,  # max waiting time (minutes)
        720,  # max travel time (12 hours)
        False,  # don't force start to zero
        'Time'
    )
    time_dimension = routing.GetDimensionOrDie('Time')
    
    # Set time windows for stores
    for node in range(num_farmers, total_nodes):
        index = manager.NodeToIndex(node)
        time_dimension.CumulVar(index).SetRange(
            time_windows[node][0], time_windows[node][1]
        )
    
    # Set time windows for start/end depots (farmers are depots)
    for vehicle_id in range(num_vehicles):
        start_index = routing.Start(vehicle_id)
        time_dimension.CumulVar(start_index).SetRange(0, 720)
        end_index = routing.End(vehicle_id)
        time_dimension.CumulVar(end_index).SetRange(0, 720)
    
    # Set first solution heuristic
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.seconds = 10
    
    # Solve
    solution = routing.SolveWithParameters(search_parameters)
    
    if not solution:
        return None
    
    # Extract routes
    routes = {}
    for vehicle_id in range(num_vehicles):
        index = routing.Start(vehicle_id)
        route_nodes = []
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            route_nodes.append(node)
            index = solution.Value(routing.NextVar(index))
        if len(route_nodes) > 1:  # Only if there's a route
            truck_id = trucks_df.iloc[vehicle_id]['Truck_ID']
            routes[truck_id] = route_nodes
    
    return routes


def calculate_route_metrics(routes, farmers_df, stores_df, trucks_df, distance_matrix):
    """
    Calculates total distance, fuel, time, cost, carbon for each route.
    """
    metrics = {}
    total_distance = 0
    total_fuel = 0
    total_cost = 0
    total_carbon = 0
    total_time = 0
    
    for truck_id, route_nodes in routes.items():
        # Get truck details
        truck = trucks_df[trucks_df['Truck_ID'] == truck_id].iloc[0]
        fuel_efficiency = truck['Fuel_Efficiency_kmpl']
        
        # Calculate distance for this route
        route_distance = 0
        for i in range(len(route_nodes) - 1):
            from_node = route_nodes[i]
            to_node = route_nodes[i+1]
            route_distance += distance_matrix[from_node][to_node]
        
        # Calculate metrics
        fuel_used = route_distance / fuel_efficiency
        cost = route_distance * 15  # ₹15 per km average
        carbon = fuel_used * 2.68  # kg CO2 per liter
        
        total_distance += route_distance
        total_fuel += fuel_used
        total_cost += cost
        total_carbon += carbon
        total_time += route_distance / 40  # hours at 40 km/h
        
        metrics[truck_id] = {
            'distance_km': round(route_distance, 1),
            'fuel_liters': round(fuel_used, 1),
            'cost_rs': round(cost, 0),
            'carbon_kg': round(carbon, 1),
            'time_hours': round(route_distance / 40, 1),
            'stops': len(route_nodes) - 1
        }
    
    # Summary
    summary = {
        'total_distance_km': round(total_distance, 1),
        'total_fuel_liters': round(total_fuel, 1),
        'total_cost_rs': round(total_cost, 0),
        'total_carbon_kg': round(total_carbon, 1),
        'total_time_hours': round(total_time, 1),
        'num_vehicles_used': len(routes),
        'routes': metrics
    }
    
    return summary