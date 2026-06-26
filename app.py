from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import pandas as pd
from logistics_optimizer import LogisticsOptimizer
import folium
import json

app = Flask(__name__)
CORS(app)

# Initialize the optimizer
optimizer = LogisticsOptimizer()

# Load all available data
try:
    logistics_data = pd.read_csv('logistics_data.csv')
except Exception as e:
    print(f"Warning: Could not load logistics data: {e}")
    logistics_data = pd.DataFrame()

try:
    container_status = pd.read_csv('container_status.csv')
except Exception as e:
    print(f"Warning: Could not load container status: {e}")
    container_status = pd.DataFrame()

try:
    # Try to load port locations with different possible column names
    port_locations = pd.read_csv('port_locations.csv')
    
    # Standardize column names if needed
    if 'latitude' in port_locations.columns and 'lat' not in port_locations.columns:
        port_locations['lat'] = port_locations['latitude']
    if 'longitude' in port_locations.columns and 'lng' not in port_locations.columns:
        port_locations['lng'] = port_locations['longitude']
    if 'port_name' in port_locations.columns and 'name' not in port_locations.columns:
        port_locations['name'] = port_locations['port_name']
except Exception as e:
    print(f"Warning: Could not load port locations: {e}")
    port_locations = pd.DataFrame()

try:
    weather_data = pd.read_csv('weather_data.csv')
except Exception as e:
    print(f"Warning: Could not load weather data: {e}")
    weather_data = pd.DataFrame()

try:
    vehicle_data = pd.read_csv('vehicle_maintenance_data.csv')
except Exception as e:
    print(f"Warning: Could not load vehicle data: {e}")
    vehicle_data = pd.DataFrame()

@app.route('/')
def index():
    # Get summary statistics
    stats = {
        'total_shipments': len(logistics_data),
        'active_containers': len(container_status) if 'container_status' in globals() else 0,
        'total_ports': len(port_locations) if 'port_locations' in globals() else 0,
        'total_vehicles': len(vehicle_data) if 'vehicle_data' in globals() else 0
    }
    
    # Get transport mode distribution
    transport_dist = logistics_data['transport_mode'].value_counts().to_dict()
    
    # Get container type distribution
    container_dist = logistics_data['container_type'].value_counts().to_dict()
    
    return render_template('index.html', 
                         stats=stats,
                         transport_dist=transport_dist,
                         container_dist=container_dist)

@app.route('/optimize', methods=['POST'])
def optimize_routes():
    try:
        data = request.get_json()
        delivery_points = data.get('delivery_points', [])
        
        if not delivery_points:
            return jsonify({
                'status': 'error',
                'error': 'No delivery points provided'
            })
        
        # Optimize routes
        optimized_routes = optimizer.optimize_routes(delivery_points)
        
        # Calculate costs for each route
        route_costs = {}
        for route_id, points in optimized_routes.items():
            route_costs[route_id] = optimizer.calculate_route_costs(points)
        
        return jsonify({
            'status': 'success',
            'routes': optimized_routes,
            'costs': route_costs
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'error': str(e)
        })

@app.route('/route_map')
def route_map():
    # Create a base map centered on India
    m = folium.Map(location=[20.5937, 78.9629], zoom_start=5)
    
    # Add port locations if available
    if 'port_locations' in globals():
        for _, port in port_locations.iterrows():
            folium.Marker(
                [port['lat'], port['lng']],
                popup=port['name'],
                icon=folium.Icon(color='blue', icon='info-sign')
            ).add_to(m)
    
    # Add recent shipments
    recent_shipments = logistics_data.head(10)
    for _, shipment in recent_shipments.iterrows():
        # Origin marker
        folium.Marker(
            [shipment['origin_lat'], shipment['origin_lng']],
            popup=f"Origin: {shipment['shipment_id']}",
            icon=folium.Icon(color='green', icon='play')
        ).add_to(m)
        
        # Destination marker
        folium.Marker(
            [shipment['destination_lat'], shipment['destination_lng']],
            popup=f"Destination: {shipment['shipment_id']}",
            icon=folium.Icon(color='red', icon='stop')
        ).add_to(m)
        
        # Connect with a line
        folium.PolyLine(
            locations=[[shipment['origin_lat'], shipment['origin_lng']],
                      [shipment['destination_lat'], shipment['destination_lng']]],
            weight=2,
            color='blue',
            opacity=0.8
        ).add_to(m)
    
    return m._repr_html_()

@app.route('/api/stats')
def get_stats():
    stats = {
        'shipment_stats': {
            'total': len(logistics_data),
            'by_priority': logistics_data['delivery_priority'].value_counts().to_dict(),
            'by_mode': logistics_data['transport_mode'].value_counts().to_dict()
        },
        'container_stats': {
            'total': len(container_status) if 'container_status' in globals() else 0,
            'by_type': logistics_data['container_type'].value_counts().to_dict()
        },
        'cost_stats': {
            'average_cost': logistics_data['estimated_cost'].mean(),
            'total_cost': logistics_data['estimated_cost'].sum(),
            'by_mode': logistics_data.groupby('transport_mode')['estimated_cost'].mean().to_dict()
        }
    }
    return jsonify(stats)

@app.route('/api/shipments')
def get_shipments():
    return jsonify(logistics_data.head(10).to_dict('records'))

@app.route('/api/container_status')
def get_container_status():
    if 'container_status' in globals():
        return jsonify(container_status.head(10).to_dict('records'))
    return jsonify([])

@app.route('/api/weather')
def get_weather():
    if 'weather_data' in globals():
        return jsonify(weather_data.head(10).to_dict('records'))
    return jsonify([])

@app.route('/api/maintenance')
def get_maintenance():
    if 'vehicle_data' in globals():
        return jsonify(vehicle_data.head(10).to_dict('records'))
    return jsonify([])

if __name__ == '__main__':
    app.run(debug=True)
