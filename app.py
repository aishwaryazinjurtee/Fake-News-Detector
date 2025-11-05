from flask import Flask, render_template, request, jsonify
import joblib
import json
import os
from train_model import FakeNewsDetector
import pandas as pd

app = Flask(__name__)

# Global variables
detector = None
model_info = None

def load_model_and_info():
    """Load the trained model and model information"""
    global detector, model_info
    
    detector = FakeNewsDetector()
    
    # Load the trained model
    if os.path.exists('models/best_model.pkl'):
        success = detector.load_model('models/best_model.pkl')
        if not success:
            return False
    else:
        print("No trained model found. Please run setup first.")
        return False
    
    # Load model information
    if os.path.exists('models/advanced_model_info.json'):
        with open('models/advanced_model_info.json', 'r') as f:
            model_info = json.load(f)
        # Convert to expected format for template
        if 'all_scores' in model_info:
            model_info['accuracies'] = model_info['all_scores']
    else:
        model_info = {"best_model": "Unknown", "accuracies": {}}
    
    return True

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html', model_info=model_info)

@app.route('/predict', methods=['POST'])
def predict():
    """Predict if news is fake or real"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text.strip():
            return jsonify({'error': 'Please provide some text to analyze'})
        
        if not detector:
            return jsonify({'error': 'Model not loaded. Please run setup first.'})
        
        # Make prediction
        result, error = detector.predict(text)
        
        if error:
            return jsonify({'error': error})
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/analyze')
def analyze():
    """Analysis page with visualizations"""
    plots = []
    plot_dir = 'static/plots'
    
    if os.path.exists(plot_dir):
        for file in os.listdir(plot_dir):
            if file.endswith('.png'):
                plots.append(file)
    
    return render_template('analyze.html', plots=plots, model_info=model_info)

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

if __name__ == '__main__':
    print("Loading model...")
    if load_model_and_info():
        print("Model loaded successfully!")
        print(f"Best model: {model_info.get('best_model', 'Unknown')}")
        app.run(debug=True, port=5000)
    else:
        print("Failed to load model. Please run setup.bat first.")