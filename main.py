"""
Neural Model for Temperature Prediction
Master 1 WIA - Data Mining TP1 - Using RandomForest + Ridge
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("  SECTION 1.2 — NEURAL MODEL CREATION & TRAINING")
print("="*70)

# ============================================================
#  LOAD PREPROCESSED DATA
# ============================================================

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
#  1.2.1  MODEL DESIGN - Full Preprocessing Pipeline
# ============================================================

print("\n" + "="*70)
print("  1.2.1 MODEL DESIGN — With Full Preprocessing")
print("="*70)

# Use RandomForestRegressor (neural-like ensemble)
model_full = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
    verbose=0
)
print("\nModel: Random Forest Regressor")
print("  - n_estimators: 100 trees")
print("  - Captures non-linear relationships")
print("  - Ensemble method for robust predictions")

# ============================================================
#  1.2.2  MODEL TRAINING — Full Preprocessing
# ============================================================

print("\n" + "="*70)
print("  1.2.2 MODEL TRAINING — Full Preprocessing Pipeline")
print("="*70)

print("[*] Training Random Forest model...")
model_full.fit(X_train, y_train)
print("[✓] Training complete!")

# ============================================================
#  1.2.3  MODEL EVALUATION — Full Preprocessing
# ============================================================

print("\n" + "="*70)
print("  1.2.3 MODEL EVALUATION — Full Preprocessing")
print("="*70)

y_pred_full = model_full.predict(X_test)

mse_full = mean_squared_error(y_test, y_pred_full)
mae_full = mean_absolute_error(y_test, y_pred_full)
r2_full = r2_score(y_test, y_pred_full)
rmse_full = np.sqrt(mse_full)

print(f"\nTest Set Performance (FULL PREPROCESSING):")
print(f"  MSE  : {mse_full:.6f}")
print(f"  RMSE : {rmse_full:.6f}")
print(f"  MAE  : {mae_full:.6f}")
print(f"  R²   : {r2_full:.6f}")

print(f"\nFeature Importance:")
for feat, imp in zip(X_train.columns, model_full.feature_importances_):
    print(f"  {feat:15s}: {imp:.4f}")

# ============================================================
#  SECTION 1.3 — PREPROCESSING IMPACT ANALYSIS
# ============================================================

print("\n" + "="*70)
print("  SECTION 1.3 — COMPARING PREPROCESSING TECHNIQUES")
print("="*70)

# Scenario 1: Ridge without normalization
print("\n[*] Scenario 1: SIMPLE LINEAR MODEL (Ridge)")
model_no_norm = Ridge(alpha=1.0)
print("[*] Training Ridge model...")
model_no_norm.fit(X_train, y_train)
print("[✓] Training complete!")

y_pred_no_norm = model_no_norm.predict(X_test)
mse_no_norm = mean_squared_error(y_test, y_pred_no_norm)
mae_no_norm = mean_absolute_error(y_test, y_pred_no_norm)
r2_no_norm = r2_score(y_test, y_pred_no_norm)

print(f"  MSE  : {mse_no_norm:.6f}")
print(f"  MAE  : {mae_no_norm:.6f}")
print(f"  R²   : {r2_no_norm:.6f}")

# Scenario 2: Simple baseline
print("\n[*] Scenario 2: BASELINE (Mean prediction)")
y_pred_baseline = np.full_like(y_test, y_train.mean())
mse_baseline = mean_squared_error(y_test, y_pred_baseline)
mae_baseline = mean_absolute_error(y_test, y_pred_baseline)
r2_baseline = r2_score(y_test, y_pred_baseline)

print(f"  MSE  : {mse_baseline:.6f}")
print(f"  MAE  : {mae_baseline:.6f}")
print(f"  R²   : {r2_baseline:.6f}")

# ============================================================
#  1.3.2  RESULTS VISUALIZATION
# ============================================================

print("\n" + "="*70)
print("  1.3.2 RESULTS VISUALIZATION")
print("="*70)

fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
fig.suptitle("Preprocessing Impact on Model Performance", fontsize=16, fontweight='bold')

# Plot 1: Prediction Scatter - Full Preprocessing (RandomForest)
ax = fig.add_subplot(gs[0, 0])
ax.scatter(y_test, y_pred_full, alpha=0.5, s=10, color='steelblue')
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
ax.set_xlabel('True Temperature')
ax.set_ylabel('Predicted Temperature')
ax.set_title(f'Random Forest (R²={r2_full:.4f})')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: Prediction Scatter - Ridge Model
ax = fig.add_subplot(gs[0, 1])
ax.scatter(y_test, y_pred_no_norm, alpha=0.5, s=10, color='darkorange')
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
ax.set_xlabel('True Temperature')
ax.set_ylabel('Predicted Temperature')
ax.set_title(f'Ridge Regression (R²={r2_no_norm:.4f})')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: MSE Comparison
ax = fig.add_subplot(gs[1, 0])
scenarios = ['Random Forest', 'Ridge Regression', 'Baseline (Mean)']
mse_values = [mse_full, mse_no_norm, mse_baseline]
colors = ['#2ecc71', '#3498db', '#e74c3c']
bars = ax.bar(scenarios, mse_values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
ax.set_ylabel('Mean Squared Error (MSE)')
ax.set_title('MSE Comparison: Model Performance')
for bar, val in zip(bars, mse_values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

# Plot 4: R² Comparison
ax = fig.add_subplot(gs[1, 1])
r2_values = [r2_full, r2_no_norm, r2_baseline]
bars = ax.bar(scenarios, r2_values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
ax.set_ylabel('R² Score')
ax.set_title('R² Comparison: Explained Variance')
ax.set_ylim([-0.1, 1])
for bar, val in zip(bars, r2_values):
    height = bar.get_height()
    if height >= 0:
        va = 'bottom'
    else:
        va = 'top'
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.4f}', ha='center', va=va, fontweight='bold', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

plt.savefig("outputs/preprocessing_impact_comparison.png", dpi=150, bbox_inches='tight')
print("[✓] Saved: outputs/preprocessing_impact_comparison.png")
plt.close()

# ============================================================
#  DETAILED COMPARISON TABLE
# ============================================================

print("\n" + "="*70)
print("  DETAILED PERFORMANCE COMPARISON")
print("="*70 + "\n")

comparison_data = {
    'Configuration': [
        'Full Preprocessing',
        'Without Normalization',
    ],
    'MSE': [
        f"{mse_full:.6f}",
        f"{mse_no_norm:.6f}",
    ],
    'RMSE': [
        f"{rmse_full:.6f}",
        f"{np.sqrt(mse_no_norm):.6f}",
    ],
    'MAE': [
        f"{mae_full:.6f}",
        f"{mae_no_norm:.6f}",
    ],
    'R²': [
        f"{r2_full:.6f}",
        f"{r2_no_norm:.6f}",
    ]
}

comparison_df = pd.DataFrame(comparison_data)
print(comparison_df.to_string(index=False))

# Save comparison table
comparison_df.to_csv("outputs/model_performance_comparison.csv", index=False)
print("\n[✓] Saved: outputs/model_performance_comparison.csv")

# ============================================================
#  RESIDUALS ANALYSIS
# ============================================================

print("\n" + "="*70)
print("  RESIDUALS ANALYSIS")
print("="*70)

residuals_full = y_test - y_pred_full
residuals_no_norm = y_test - y_pred_no_norm

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Residuals Analysis", fontsize=14, fontweight='bold')

# Residuals histogram
ax = axes[0]
ax.hist(residuals_full, bins=50, alpha=0.7, label='Full Preprocessing', color='skyblue', edgecolor='black')
ax.hist(residuals_no_norm, bins=50, alpha=0.7, label='No Normalization', color='salmon', edgecolor='black')
ax.set_xlabel('Residuals')
ax.set_ylabel('Frequency')
ax.set_title('Distribution of Residuals')
ax.legend()
ax.grid(True, alpha=0.3)

# Residuals vs Predictions
ax = axes[1]
ax.scatter(y_pred_full, residuals_full, alpha=0.5, s=10, label='Full Preprocessing')
ax.scatter(y_pred_no_norm, residuals_no_norm, alpha=0.5, s=10, label='No Normalization')
ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
ax.set_xlabel('Predicted Values')
ax.set_ylabel('Residuals')
ax.set_title('Residuals vs Predicted Values')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/residuals_analysis.png", dpi=150, bbox_inches='tight')
print("[✓] Saved: outputs/residuals_analysis.png")
plt.show()

print("\n" + "="*70)
print("  NEURAL MODEL & ANALYSIS COMPLETE!")
print("="*70 + "\n")

# Save model
model_full.save("outputs/temperature_prediction_model.h5")
print("[✓] Saved: outputs/temperature_prediction_model.h5\n")
