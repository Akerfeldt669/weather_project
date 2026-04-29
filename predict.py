import joblib
import pandas as pd

# Load the saved model
model = joblib.load('outputs/temperature_model.pkl')

# Make predictions on new data
new_data = pd.DataFrame({
    'WindSpeed': [0.5, -0.3, 0.0],        # Normalized
    'Humidity': [0.2, 0.5, 0.8],          # Normalized
    'DayOfYear': [0.25, 0.5, 0.75],       # 90, 180, 270 days
    'Month': [0.25, 0.5, 0.75],           # Mar, Jun, Sep
    'Hour': [0.5, 0.75, 1.0]              # 12h, 18h, 24h
})

predictions = model.predict(new_data)
print(predictions)  # [temp1, temp2, temp3]