# app/app.py

from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the trained model
model_path = os.path.join(os.path.dirname(__file__), "../models/house_price_model.pkl")
model = joblib.load(model_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect form data
        input_data = {
            'OverallQual': float(request.form['OverallQual']),
            'GrLivArea': float(request.form['GrLivArea']),
            'GarageCars': float(request.form['GarageCars']),
            'TotalBsmtSF': float(request.form['TotalBsmtSF']),
            'YearBuilt': float(request.form['YearBuilt'])
        }

        input_df = pd.DataFrame([input_data])

        # Predict price
        prediction = model.predict(input_df)[0]

        return render_template('index.html',
                               prediction_text=f"🏠 Predicted House Price: ${prediction:,.2f}")
    except Exception as e:
        return render_template('index.html', prediction_text=f"⚠️ Error: {e}")

if __name__ == "__main__":
    app.run(debug=True)