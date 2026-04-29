"""
Test & Save Temperature Prediction Model
Master 1 WIA - Data Mining TP1
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("  TRAINING & TESTING TEMPERATURE PREDICTION MODEL")
print("="*70)


print("\n[*] Loading preprocessed data...")
df_train = pd.read_csv("outputs/train.csv")
df_val   = pd.read_csv("outputs/val.csv")
df_test  = pd.read_csv("outputs/test.csv")

print(f"Train set: {df_train.shape[0]} samples")
print(f"Val set:   {df_val.shape[0]} samples")
print(f"Test set:  {df_test.shape[0]} samples")

# ============================================================
#  FEATURE ENGINEERING: Add temporal features
# ============================================================

def add_temporal_features(df):
    """Extract temporal features from Date column"""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], utc=True)
    df["DayOfYear"] = df["Date"].dt.dayofyear / 365.0
    df["Month"] = df["Date"].dt.month / 12.0
    df["Hour"] = df["Date"].dt.hour / 24.0
    return df.drop(columns=["Date"])

print("\n[*] Adding temporal features...")
df_train = add_temporal_features(df_train)
df_val   = add_temporal_features(df_val)
df_test  = add_temporal_features(df_test)

# Prepare X (features) and y (target)
X_train = df_train[["WindSpeed", "Humidity", "DayOfYear", "Month", "Hour"]]
y_train = df_train["Temperature"]

X_val = df_val[["WindSpeed", "Humidity", "DayOfYear", "Month", "Hour"]]
y_val = df_val["Temperature"]

X_test = df_test[["WindSpeed", "Humidity", "DayOfYear", "Month", "Hour"]]
y_test = df_test["Temperature"]

print(f"Features shape: {X_train.shape}")
print(f"Target shape:   {y_train.shape}")

# ============================================================
#  TRAIN MODEL
# ============================================================

print("\n" + "="*70)
print("  TRAINING RANDOM FOREST MODEL")
print("="*70)

print("\n[*] Training Random Forest Regressor...")
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
    verbose=0
)

model.fit(X_train, y_train)
print("[✓] Training complete!")

# ============================================================
#  EVALUATE MODEL ON TEST SET
# ============================================================

print("\n" + "="*70)
print("  MODEL EVALUATION ON TEST SET")
print("="*70)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"\nTest Set Performance:")
print(f"  MSE  : {mse:.6f}")
print(f"  RMSE : {rmse:.6f}")
print(f"  MAE  : {mae:.6f}°C")
print(f"  R²   : {r2:.6f}")

print(f"\nFeature Importance:")
for feat, imp in zip(X_train.columns, model.feature_importances_):
    print(f"  {feat:15s}: {imp:.4f} ({imp*100:.1f}%)")

# ============================================================
#  SAVE MODEL
# ============================================================

print("\n" + "="*70)
print("  SAVING MODEL")
print("="*70)

model_path = "outputs/temperature_model.pkl"
joblib.dump(model, model_path)
print(f"\n[✓] Model saved to: {model_path}")

# ============================================================
#  SAMPLE PREDICTIONS
# ============================================================

print("\n" + "="*70)
print("  SAMPLE PREDICTIONS (First 10 Test Samples)")
print("="*70 + "\n")

print(f"{'Index':5s} | {'True Temp':10s} | {'Predicted':10s} | {'Error':10s} | {'% Error':10s}")
print("-" * 60)

for i in range(min(10, len(y_test))):
    true_val = y_test.iloc[i]
    pred_val = y_pred[i]
    error = pred_val - true_val
    pct_error = (error / true_val * 100) if true_val != 0 else 0
    
    print(f"{i:5d} | {true_val:10.3f} | {pred_val:10.3f} | {error:+10.3f} | {pct_error:+10.2f}%")

# ============================================================
#  HOW TO USE THE MODEL
# ============================================================

print("\n" + "="*70)
print("  HOW TO USE THE SAVED MODEL")
print("="*70)

usage_code = """
# Load the model
import joblib
model = joblib.load('outputs/temperature_model.pkl')

# Make predictions on new data
import pandas as pd
new_data = pd.DataFrame({
    'WindSpeed': [0.5, -0.3, 0.0],
    'Humidity': [0.2, 0.5, 0.8],
    'DayOfYear': [0.25, 0.5, 0.75],
    'Month': [0.25, 0.5, 0.75],
    'Hour': [0.5, 0.75, 1.0]
})

predictions = model.predict(new_data)
print(predictions)  # Output: array of temperature predictions
"""

print("\n" + usage_code)

print("\n" + "="*70)
print("  MODEL & TESTING COMPLETE!")
print("="*70 + "\n")

print("[✓] Model file: outputs/temperature_model.pkl")
print("[✓] Use joblib.load() to load and make predictions")
print("[✓] All features must be normalized (mean=0, std=1)")
print()
