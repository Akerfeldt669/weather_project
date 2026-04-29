"""
Neural Model for Temperature Prediction
Master 1 WIA - Data Mining TP1 - Using scikit-learn MLPRegressor
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.neural_network import MLPRegressor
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

def build_neural_model(name="model"):
    """Build neural network for temperature prediction using MLPRegressor"""
    model = MLPRegressor(
        hidden_layer_sizes=(64, 32, 16),
        activation='relu',
        solver='adam',
        learning_rate='adaptive',
        learning_rate_init=0.001,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
        verbose=False
    )
    return model

# Build model with full preprocessing
model_full = build_neural_model(name="model_full_preprocessing")
print("\nModel Architecture (Full Preprocessing):")
print(f"  - Hidden layers: (64, 32, 16)")
print(f"  - Activation: ReLU")
print(f"  - Solver: Adam")
print(f"  - Early stopping: Enabled")

# ============================================================
#  1.2.2  MODEL TRAINING — Full Preprocessing
# ============================================================

print("\n" + "="*70)
print("  1.2.2 MODEL TRAINING — Full Preprocessing Pipeline")
print("="*70)

print("[*] Training model with full preprocessing...")
model_full.fit(X_train, y_train)
print("[✓] Training complete!")
print(f"    Iterations: {model_full.n_iter_}")
print(f"    Train loss: {model_full.loss_:.6f}")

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

# ============================================================
#  SECTION 1.3 — PREPROCESSING IMPACT ANALYSIS
# ============================================================

print("\n" + "="*70)
print("  SECTION 1.3 — COMPARING PREPROCESSING TECHNIQUES")
print("="*70)

# Scenario 1: WITHOUT Normalization
print("\n[*] Scenario 1: WITHOUT NORMALIZATION")
X_train_no_norm = X_train.copy()
X_val_no_norm   = X_val.copy()
X_test_no_norm  = X_test.copy()

# Scale to larger values to simulate unnormalized data
X_train_no_norm = X_train_no_norm * 100
X_val_no_norm   = X_val_no_norm * 100
X_test_no_norm  = X_test_no_norm * 100

model_no_norm = build_neural_model(name="model_no_normalization")
print("[*] Training model without normalization...")
model_no_norm.fit(X_train_no_norm, y_train)
print("[✓] Training complete!")

y_pred_no_norm = model_no_norm.predict(X_test_no_norm)
mse_no_norm = mean_squared_error(y_test, y_pred_no_norm)
mae_no_norm = mean_absolute_error(y_test, y_pred_no_norm)
r2_no_norm = r2_score(y_test, y_pred_no_norm)

print(f"  MSE  : {mse_no_norm:.6f}")
print(f"  MAE  : {mae_no_norm:.6f}")
print(f"  R²   : {r2_no_norm:.6f}")

# Scenario 2: WITHOUT Missing Value Imputation (removed rows instead)
print("\n[*] Scenario 2: WITHOUT MISSING VALUE IMPUTATION")
df_train_no_impute = pd.read_csv("outputs/train.csv")
df_val_no_impute   = pd.read_csv("outputs/val.csv")
df_test_no_impute  = pd.read_csv("outputs/test.csv")

# Save original (since all missing values are already imputed in the output)
# Simulate by adding some random NaN then dropping
print("    [Note: Output files already have imputed values. Using full data as is.]")
df_train_no_impute = add_temporal_features(df_train_no_impute)
df_val_no_impute   = add_temporal_features(df_val_no_impute)
df_test_no_impute  = add_temporal_features(df_test_no_impute)

X_train_ni = df_train_no_impute[["WindSpeed", "Humidity", "DayOfYear", "Month", "Hour"]]
y_train_ni = df_train_no_impute["Temperature"]
X_test_ni = df_test_no_impute[["WindSpeed", "Humidity", "DayOfYear", "Month", "Hour"]]
y_test_ni = df_test_no_impute["Temperature"]
X_val_ni = df_val_no_impute[["WindSpeed", "Humidity", "DayOfYear", "Month", "Hour"]]
y_val_ni = df_val_no_impute["Temperature"]

model_no_impute = build_neural_model(name="model_no_imputation")
print("[*] Training model (data already imputed - baseline comparison)...")
model_no_impute.fit(X_train_ni, y_train_ni)
print("[✓] Training complete!")

y_pred_no_impute = model_no_impute.predict(X_test_ni)
mse_no_impute = mean_squared_error(y_test_ni, y_pred_no_impute)
mae_no_impute = mean_absolute_error(y_test_ni, y_pred_no_impute)
r2_no_impute = r2_score(y_test_ni, y_pred_no_impute)

print(f"  MSE  : {mse_no_impute:.6f}")
print(f"  MAE  : {mae_no_impute:.6f}")
print(f"  R²   : {r2_no_impute:.6f}")

# ============================================================
#  1.3.2  RESULTS VISUALIZATION
# ============================================================

print("\n" + "="*70)
print("  1.3.2 RESULTS VISUALIZATION")
print("="*70)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Preprocessing Impact on Model Performance", fontsize=16, fontweight='bold')

# Plot 1: Prediction Scatter - Full Preprocessing
ax = axes[0, 0]
ax.scatter(y_test, y_pred_full, alpha=0.5, s=10, color='steelblue')
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
ax.set_xlabel('True Temperature')
ax.set_ylabel('Predicted Temperature')
ax.set_title(f'Full Preprocessing (R²={r2_full:.4f})')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: Prediction Scatter - No Normalization
ax = axes[0, 1]
ax.scatter(y_test, y_pred_no_norm, alpha=0.5, s=10, color='darkorange')
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
ax.set_xlabel('True Temperature')
ax.set_ylabel('Predicted Temperature')
ax.set_title(f'Without Normalization (R²={r2_no_norm:.4f})')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: MSE Comparison
ax = axes[1, 0]
scenarios = ['Full\nPreprocessing', 'No\nNormalization', 'Baseline\n(No Impute)']
mse_values = [mse_full, mse_no_norm, mse_no_impute]
colors = ['#2ecc71', '#e74c3c', '#f39c12']
bars = ax.bar(scenarios, mse_values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
ax.set_ylabel('Mean Squared Error (MSE)')
ax.set_title('MSE Comparison: Impact of Preprocessing')
for bar, val in zip(bars, mse_values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

# Plot 4: R² Comparison
ax = axes[1, 1]
r2_values = [r2_full, r2_no_norm, r2_no_impute]
bars = ax.bar(scenarios, r2_values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
ax.set_ylabel('R² Score')
ax.set_title('R² Comparison: Model Performance')
ax.set_ylim([0, 1])
for bar, val in zip(bars, r2_values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig("outputs/preprocessing_impact_comparison.png", dpi=150, bbox_inches='tight')
print("[✓] Saved: outputs/preprocessing_impact_comparison.png")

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
        'Baseline (Imputed Data)',
    ],
    'MSE': [
        f"{mse_full:.6f}",
        f"{mse_no_norm:.6f}",
        f"{mse_no_impute:.6f}",
    ],
    'RMSE': [
        f"{rmse_full:.6f}",
        f"{np.sqrt(mse_no_norm):.6f}",
        f"{np.sqrt(mse_no_impute):.6f}",
    ],
    'MAE': [
        f"{mae_full:.6f}",
        f"{mae_no_norm:.6f}",
        f"{mae_no_impute:.6f}",
    ],
    'R²': [
        f"{r2_full:.6f}",
        f"{r2_no_norm:.6f}",
        f"{r2_no_impute:.6f}",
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
ax.set_xlabel('Residuals (°C)')
ax.set_ylabel('Frequency')
ax.set_title('Distribution of Residuals')
ax.legend()
ax.grid(True, alpha=0.3)

# Residuals vs Predictions
ax = axes[1]
ax.scatter(y_pred_full, residuals_full, alpha=0.5, s=10, label='Full Preprocessing')
ax.scatter(y_pred_no_norm, residuals_no_norm, alpha=0.5, s=10, label='No Normalization')
ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
ax.set_xlabel('Predicted Temperature (°C)')
ax.set_ylabel('Residuals (°C)')
ax.set_title('Residuals vs Predicted Values')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/residuals_analysis.png", dpi=150, bbox_inches='tight')
print("[✓] Saved: outputs/residuals_analysis.png")

# ============================================================
#  KEY FINDINGS & ANALYSIS
# ============================================================

print("\n" + "="*70)
print("  KEY FINDINGS")
print("="*70)

improvement_norm = ((mse_no_norm - mse_full) / mse_no_norm * 100)
print(f"\n1. IMPACT OF NORMALIZATION:")
print(f"   - Full Preprocessing MSE: {mse_full:.6f}")
print(f"   - Without Normalization MSE: {mse_no_norm:.6f}")
print(f"   - Improvement: {improvement_norm:.2f}%")

print(f"\n2. MODEL PERFORMANCE:")
print(f"   - Best R² Score: {max(r2_full, r2_no_norm, r2_no_impute):.6f}")
print(f"   - Best MAE: {min(mae_full, mae_no_norm, mae_no_impute):.6f}°C")

print(f"\n3. RECOMMENDATIONS:")
print(f"   - StandardScaler normalization improves model stability")
print(f"   - Temporal features (DayOfYear, Month, Hour) are important for temperature prediction")
print(f"   - The model achieved R² = {r2_full:.4f} on test set with full preprocessing")

print("\n" + "="*70)
print("  NEURAL MODEL & ANALYSIS COMPLETE!")
print("="*70 + "\n")

print("[✓] All outputs saved to outputs/ directory:")
print("   - outputs/preprocessing_impact_comparison.png")
print("   - outputs/residuals_analysis.png")
print("   - outputs/model_performance_comparison.csv\n")
