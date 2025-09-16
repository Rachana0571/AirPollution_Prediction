from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load the scaler and model
scaler = joblib.load('scaler.pkl')
model = joblib.load('air_pollution_model.pkl')

def calculate_so2_sub_index(so2):
    if so2 <= 40:
        return so2 * 50 / 40
    elif so2 <= 80:
        return 50 + (so2 - 40) * 50 / 40
    elif so2 <= 380:
        return 100 + (so2 - 80) * 100 / 300
    elif so2 <= 800:
        return 200 + (so2 - 380) * 100 / 420
    elif so2 <= 1600:
        return 300 + (so2 - 800) * 100 / 800
    else:
        return 400 + (so2 - 1600) * 100 / 800

def calculate_no2_sub_index(no2):
    if no2 <= 40:
        return no2 * 50 / 40
    elif no2 <= 80:
        return 50 + (no2 - 40) * 50 / 40
    elif no2 <= 180:
        return 100 + (no2 - 80) * 100 / 100
    elif no2 <= 280:
        return 200 + (no2 - 180) * 100 / 100
    elif no2 <= 400:
        return 300 + (no2 - 280) * 100 / 120
    else:
        return 400 + (no2 - 400) * 100 / 120

def calculate_spm_sub_index(spm):
    if spm <= 50:
        return spm * 50 / 50
    elif spm <= 100:
        return 50 + (spm - 50) * 50 / 50
    elif spm <= 250:
        return 100 + (spm - 100) * 100 / 150
    elif spm <= 350:
        return 200 + (spm - 250) * 100 / 100
    elif spm <= 430:
        return 300 + (spm - 350) * 100 / 80
    else:
        return 400 + (spm - 430) * 100 / 80

def calculate_rspm_sub_index(rspm):
    if rspm <= 50:
        return rspm * 50 / 50
    elif rspm <= 100:
        return 50 + (rspm - 50) * 50 / 50
    elif rspm <= 250:
        return 100 + (rspm - 100) * 100 / 150
    elif rspm <= 350:
        return 200 + (rspm - 250) * 100 / 100
    elif rspm <= 430:
        return 300 + (rspm - 350) * 100 / 80
    else:
        return 400 + (rspm - 430) * 100 / 80

def categorize_aqi(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 150:
        return "Unhealthy for sensitive groups"
    elif aqi <= 200:
        return "Unhealthy"
    elif aqi <= 300:
        return "Very Unhealthy"
    else:
        return "Hazardous"

def predict_aqi(sample_input):
    sample_df = pd.DataFrame([sample_input])
    
    sample_df['so2_sub_index'] = sample_df['so2'].apply(calculate_so2_sub_index)
    sample_df['no2_sub_index'] = sample_df['no2'].apply(calculate_no2_sub_index)
    sample_df['spm_sub_index'] = sample_df['spm'].apply(calculate_spm_sub_index)
    sample_df['rspm_sub_index'] = sample_df['rspm'].apply(calculate_rspm_sub_index)
    
    sample_scaled = scaler.transform(sample_df[['so2', 'no2', 'rspm', 'spm']])
    
    sample_prediction = model.predict(sample_scaled)
    
    aqi_category = categorize_aqi(sample_prediction[0])
    
    return sample_prediction[0], aqi_category

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    predicted_aqi = None
    aqi_category = None
    user_input = {'so2': 0, 'no2': 0, 'rspm': 0, 'spm': 0}
    
    if request.method == 'POST':
        user_input['so2'] = float(request.form['so2'])
        user_input['no2'] = float(request.form['no2'])
        user_input['rspm'] = float(request.form['rspm'])
        user_input['spm'] = float(request.form['spm'])
        
        predicted_aqi, aqi_category = predict_aqi(user_input)
    
    return render_template('predict.html', user_input=user_input, predicted_aqi=predicted_aqi, aqi_category=aqi_category)

if __name__ == '__main__':
    app.run(debug=True)
    