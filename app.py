from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import random
from datetime import datetime, timedelta
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import pickle
import os
import json

app = Flask(__name__)
CORS(app)

# Initialize ML model and scaler
model = None
scaler = None

# Activity emission factors
EMISSION_FACTORS = {
    'social_media': 0.05,
    'streaming': 0.055,
    'car': 0.192,
    'public_transport': 0.089,
    'flight': 0.255,
    'electricity': 0.475,
    'online_shopping': 1.2,
    'food_delivery': 2.5
}

def generate_training_data(samples=1000):
    """Generate synthetic training data for ML model"""
    X = []
    y = []
    
    for _ in range(samples):
        # Generate random activity values
        social_media = random.uniform(0.5, 6)
        streaming = random.uniform(0.5, 4)
        car = random.uniform(0, 50)
        public_transport = random.uniform(0, 30)
        flight = random.choice([0] * 20 + [random.uniform(0, 800)])
        electricity = random.uniform(10, 25)
        online_shopping = random.uniform(0, 3)
        food_delivery = random.uniform(0, 2)
        
        # Calculate total CO2
        total_co2 = (
            social_media * EMISSION_FACTORS['social_media'] +
            streaming * EMISSION_FACTORS['streaming'] +
            car * EMISSION_FACTORS['car'] +
            public_transport * EMISSION_FACTORS['public_transport'] +
            flight * EMISSION_FACTORS['flight'] +
            electricity * EMISSION_FACTORS['electricity'] +
            online_shopping * EMISSION_FACTORS['online_shopping'] +
            food_delivery * EMISSION_FACTORS['food_delivery']
        )
        
        # Add some noise to make it more realistic
        total_co2 += random.uniform(-0.5, 0.5)
        
        X.append([social_media, streaming, car, public_transport, 
                  flight, electricity, online_shopping, food_delivery])
        y.append(total_co2)
    
    return np.array(X), np.array(y)

def train_model():
    """Train the ML model"""
    global model, scaler
    
    print("Training ML model...")
    X, y = generate_training_data(samples=2000)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train Random Forest model
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_scaled, y)
    
    # Calculate training accuracy
    train_score = model.score(X_scaled, y)
    print(f"Model trained! R² Score: {train_score:.4f}")
    
    # Save model
    try:
        with open('carbon_model.pkl', 'wb') as f:
            pickle.dump(model, f)
        with open('scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        print("Model saved successfully!")
    except Exception as e:
        print(f"Error saving model: {e}")

def load_model():
    """Load trained model or train new one"""
    global model, scaler
    
    if os.path.exists('carbon_model.pkl') and os.path.exists('scaler.pkl'):
        print("Loading existing model...")
        try:
            with open('carbon_model.pkl', 'rb') as f:
                model = pickle.load(f)
            with open('scaler.pkl', 'rb') as f:
                scaler = pickle.load(f)
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            train_model()
    else:
        train_model()

def generate_synthetic_data(days=30):
    """Generate synthetic dataset"""
    activities = {
        'social_media': {
            'name': 'Social Media Usage',
            'unit': 'hours',
            'co2_per_unit': 0.05,
            'range': (1, 6)
        },
        'streaming': {
            'name': 'Video Streaming',
            'unit': 'hours',
            'co2_per_unit': 0.055,
            'range': (0.5, 4)
        },
        'car': {
            'name': 'Car Travel',
            'unit': 'km',
            'co2_per_unit': 0.192,
            'range': (5, 50)
        },
        'public_transport': {
            'name': 'Public Transport',
            'unit': 'km',
            'co2_per_unit': 0.089,
            'range': (0, 30)
        },
        'flight': {
            'name': 'Air Travel',
            'unit': 'km',
            'co2_per_unit': 0.255,
            'range': (0, 0)
        },
        'electricity': {
            'name': 'Home Electricity',
            'unit': 'kWh',
            'co2_per_unit': 0.475,
            'range': (10, 25)
        },
        'online_shopping': {
            'name': 'Online Shopping',
            'unit': 'items',
            'co2_per_unit': 1.2,
            'range': (0, 3)
        },
        'food_delivery': {
            'name': 'Food Delivery',
            'unit': 'orders',
            'co2_per_unit': 2.5,
            'range': (0, 2)
        }
    }
    
    data = []
    start_date = datetime.now() - timedelta(days=days)
    
    for i in range(days):
        date = (start_date + timedelta(days=i)).strftime('%Y-%m-%d')
        day_data = {'date': date, 'activities': {}}
        total_co2 = 0
        
        for activity_id, activity in activities.items():
            if activity_id == 'flight':
                usage = random.choice([0] * 25 + [random.randint(200, 800)])
            else:
                usage = round(random.uniform(*activity['range']), 2)
            
            co2 = round(usage * activity['co2_per_unit'], 2)
            total_co2 += co2
            
            day_data['activities'][activity_id] = {
                'name': activity['name'],
                'usage': usage,
                'unit': activity['unit'],
                'co2': co2
            }
        
        day_data['total_co2'] = round(total_co2, 2)
        data.append(day_data)
    
    return data

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/data')
def get_data():
    days = request.args.get('days', default=30, type=int)
    data = generate_synthetic_data(days)
    return jsonify(data)

@app.route('/api/predict', methods=['POST'])
def predict_emission():
    """Predict total CO2 emissions using ML model"""
    print("Predict endpoint called!")
    
    try:
        # Get data from request
        data = request.get_json()
        print(f"Received data: {data}")
        
        if not data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400
        
        # Check if model is loaded
        if model is None or scaler is None:
            print("Model not loaded, loading now...")
            load_model()
        
        # Extract features in correct order
        features = [
            float(data.get('social_media', 0)),
            float(data.get('streaming', 0)),
            float(data.get('car', 0)),
            float(data.get('public_transport', 0)),
            float(data.get('flight', 0)),
            float(data.get('electricity', 0)),
            float(data.get('online_shopping', 0)),
            float(data.get('food_delivery', 0))
        ]
        
        print(f"Features: {features}")
        
        # Scale features
        features_scaled = scaler.transform([features])
        
        # Predict
        prediction = model.predict(features_scaled)[0]
        print(f"Prediction: {prediction}")
        
        # Calculate breakdown
        breakdown = {
            'social_media': round(features[0] * EMISSION_FACTORS['social_media'], 2),
            'streaming': round(features[1] * EMISSION_FACTORS['streaming'], 2),
            'car': round(features[2] * EMISSION_FACTORS['car'], 2),
            'public_transport': round(features[3] * EMISSION_FACTORS['public_transport'], 2),
            'flight': round(features[4] * EMISSION_FACTORS['flight'], 2),
            'electricity': round(features[5] * EMISSION_FACTORS['electricity'], 2),
            'online_shopping': round(features[6] * EMISSION_FACTORS['online_shopping'], 2),
            'food_delivery': round(features[7] * EMISSION_FACTORS['food_delivery'], 2)
        }
        
        result = {
            'success': True,
            'predicted_co2': round(prediction, 2),
            'breakdown': breakdown,
            'input_features': {
                'social_media': features[0],
                'streaming': features[1],
                'car': features[2],
                'public_transport': features[3],
                'flight': features[4],
                'electricity': features[5],
                'online_shopping': features[6],
                'food_delivery': features[7]
            }
        }
        
        print(f"Returning result: {result}")
        return jsonify(result)
    
    except Exception as e:
        print(f"Error in predict_emission: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/statistics')
def get_statistics():
    data = generate_synthetic_data(30)
    
    total_co2 = sum(day['total_co2'] for day in data)
    avg_daily = round(total_co2 / len(data), 2)
    
    activity_totals = {}
    for day in data:
        for activity_id, activity_data in day['activities'].items():
            if activity_id not in activity_totals:
                activity_totals[activity_id] = {
                    'name': activity_data['name'],
                    'total_co2': 0
                }
            activity_totals[activity_id]['total_co2'] += activity_data['co2']
    
    for activity in activity_totals.values():
        activity['total_co2'] = round(activity['total_co2'], 2)
    
    return jsonify({
        'total_co2': round(total_co2, 2),
        'average_daily': avg_daily,
        'activity_breakdown': activity_totals,
        'total_days': len(data)
    })

@app.route('/api/model-info')
def model_info():
    """Get model information"""
    if model is not None:
        return jsonify({
            'model_type': 'Random Forest Regressor',
            'features': [
                'Social Media (hours)',
                'Streaming (hours)',
                'Car Travel (km)',
                'Public Transport (km)',
                'Air Travel (km)',
                'Electricity (kWh)',
                'Online Shopping (items)',
                'Food Delivery (orders)'
            ],
            'status': 'trained'
        })
    return jsonify({'status': 'not trained'}), 404

@app.route('/api/test', methods=['GET', 'POST'])
def test():
    """Test endpoint to verify routes are working"""
    return jsonify({'status': 'ok', 'message': 'API is working!'})

if __name__ == '__main__':
    print("Starting Flask application...")
    print("Loading ML model...")
    load_model()
    print("Model loaded successfully!")
    print("\nAvailable routes:")
    print("  GET  /")
    print("  GET  /api/data")
    print("  POST /api/predict")
    print("  GET  /api/statistics")
    print("  GET  /api/model-info")
    print("  GET/POST /api/test")
    print("\nServer starting on http://localhost:5000")
    app.run(debug=True, port=5000, host='0.0.0.0')