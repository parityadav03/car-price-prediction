from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model and columns
with open('model/model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('model/columns.pkl', 'rb') as f:
    model_columns = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        present_price = float(request.form['present_price'])
        kms_driven = float(request.form['kms_driven'])
        owner = int(request.form['owner'])
        car_age = int(request.form['car_age'])
        fuel_type = request.form['fuel_type']
        seller_type = request.form['seller_type']
        transmission = request.form['transmission']

        input_data = {
            'Present_Price': present_price,
            'Kms_Driven': kms_driven,
            'Owner': owner,
            'Car_Age': car_age,
            'Fuel_Type_Diesel': 1 if fuel_type == 'Diesel' else 0,
            'Fuel_Type_Petrol': 1 if fuel_type == 'Petrol' else 0,
            'Seller_Type_Individual': 1 if seller_type == 'Individual' else 0,
            'Transmission_Manual': 1 if transmission == 'Manual' else 0,
        }

        input_df = pd.DataFrame([input_data])
        input_df = input_df.reindex(columns=model_columns, fill_value=0)

        prediction = model.predict(input_df)[0]
        output = round(prediction, 2)

        return render_template('index.html',
                             prediction=True,
                             price=output,
                             form_data=request.form)
    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True)