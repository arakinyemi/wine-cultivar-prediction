import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, render_template

app = Flask(__name__)

# Load the model
MODEL_PATH = os.path.join('model', 'wine_cultivar_model.pkl')

try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    print(f"Error: Model not found at {MODEL_PATH}")
    model = None

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_text = None
    
    if request.method == 'POST':
        if model is None:
            return render_template('index.html', prediction_text="Error: Model not loaded.")
        
        try:
            # Extract features from form
            features = [
                float(request.form['alcohol']),
                float(request.form['flavanoids']),
                float(request.form['color_intensity']),
                float(request.form['hue']),
                float(request.form['proline']),
                float(request.form['magnesium'])
            ]
            
            # Create a DataFrame with the correct feature names
            feature_names = ['alcohol', 'flavanoids', 'color_intensity', 'hue', 'proline', 'magnesium']
            input_df = pd.DataFrame([features], columns=feature_names)
            
            # Make prediction
            prediction = model.predict(input_df)[0]
            
            # Map prediction to Cultivar name
            # Assuming class_0 -> Cultivar 1, class_1 -> Cultivar 2, class_2 -> Cultivar 3
            cultivar_map = {0: "Cultivar 1", 1: "Cultivar 2", 2: "Cultivar 3"}
            result = cultivar_map.get(prediction, f"Class {prediction}")
            
            prediction_text = f"Predicted Origin: {result}"
            
        except Exception as e:
            prediction_text = f"Error: {str(e)}"

    return render_template('index.html', prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)
