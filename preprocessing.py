import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

# ============================================================
#  1.1.1  DATA CLEANING
# ============================================================
print("=" * 50)
print("  STEP 1 — DATA CLEANING")
print("=" * 50)

# --- Load ---
df = pd.read_csv("data/weatherHistory.csv")
print(f"Raw shape: {df.shape}")

# --- Rename only the 4 required columns ---
df.rename(columns={
    "Formatted Date":   "Date",
    "Temperature (C)":  "Temperature",
    "Wind Speed (km/h)":"WindSpeed",
    "Humidity":         "Humidity",
}, inplace=True)

# --- Keep ONLY the 4 required columns ---
df = df[["Date", "Temperature", "WindSpeed", "Humidity"]]
print("Kept only: Date, Temperature, WindSpeed, Humidity")

# --- Remove duplicates ---
before = len(df)
df = df.drop_duplicates()
print(f"Removed duplicates: {before - len(df)} rows dropped")

# --- Remove incomplete records (rows where ALL 3 numeric fields are NaN) ---
key_cols = ["Temperature", "WindSpeed", "Humidity"]
before = len(df)
df = df.dropna(how="all", subset=key_cols)
print(f"Removed fully empty records: {before - len(df)} rows dropped")

# --- Parse date ---
df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)
invalid = df["Date"].isnull().sum()
df = df.dropna(subset=["Date"])
print(f"Removed invalid dates: {invalid} rows dropped")

# --- Manual aberrant value correction ---
df.loc[(df["Temperature"] < -50) | (df["Temperature"] > 60), "Temperature"] = np.nan
df.loc[(df["WindSpeed"] < 0)     | (df["WindSpeed"] > 150),  "WindSpeed"]   = np.nan
df.loc[(df["Humidity"] < 0)      | (df["Humidity"] > 1),     "Humidity"]    = np.nan
print("Manual aberrant value check done (impossible ranges → NaN)")

# --- IsolationForest: detect subtle statistical outliers ---
df_temp = df[key_cols].fillna(df[key_cols].mean())
iso = IsolationForest(contamination=0.01, random_state=42)
outlier_labels = iso.fit_predict(df_temp)   # 1 = normal | -1 = outlier
n_outliers = (outlier_labels == -1).sum()
print(f"IsolationForest detected {n_outliers} outliers → set to NaN")
df.loc[outlier_labels == -1, key_cols] = np.nan

print(f"\nShape after cleaning: {df.shape}")
print(f"Missing values after cleaning:\n{df[key_cols].isnull().sum()}\n")


# ============================================================
#  1.1.2  HANDLING MISSING VALUES
# ============================================================

print("=" * 50)
print("  STEP 2 — HANDLING MISSING VALUES")
print("=" * 50)

print(f"Missing before imputation:\n{df[key_cols].isnull().sum()}\n")

# --- SimpleImputer: fills NaN with the mean of the column ---
simple_imp = SimpleImputer(strategy="mean")
df_simple = df.copy()
df_simple[key_cols] = simple_imp.fit_transform(df[key_cols])
print("SimpleImputer (mean) applied")

# --- KNNImputer: fills NaN using K nearest neighbors ---
knn_imp = KNNImputer(n_neighbors=5)
df_knn = df.copy()
df_knn[key_cols] = knn_imp.fit_transform(df[key_cols])
print("KNNImputer (k=5) applied")

# --- IterativeImputer: models each feature as function of others ---
iter_imp = IterativeImputer(max_iter=10, random_state=42)
df_iter = df.copy()
df_iter[key_cols] = iter_imp.fit_transform(df[key_cols])
print("IterativeImputer applied")

# Final choice: KNNImputer
df = df_knn.copy()
print("\n>> Final choice: KNNImputer (best balance of accuracy and speed)")
print(f"Missing after imputation:\n{df[key_cols].isnull().sum()}\n")


# ============================================================
#  1.1.3  DATA NORMALIZATION
# ============================================================

print("=" * 50)
print("  STEP 3 — NORMALIZATION")
print("=" * 50)

# --- StandardScaler: mean=0, std=1 ---
std_scaler = StandardScaler()
df_standard = df.copy()
df_standard[key_cols] = std_scaler.fit_transform(df[key_cols])
print("StandardScaler applied  → mean=0, std=1")

# --- MinMaxScaler: scales to [0, 1] ---
minmax_scaler = MinMaxScaler()
df_minmax = df.copy()
df_minmax[key_cols] = minmax_scaler.fit_transform(df[key_cols])
print("MinMaxScaler applied    → range [0, 1]")

# --- RobustScaler: uses median & IQR ---
robust_scaler = RobustScaler()
df_robust = df.copy()
df_robust[key_cols] = robust_scaler.fit_transform(df[key_cols])
print("RobustScaler applied    → median=0, scaled by IQR")

# Final choice: StandardScaler
df = df_standard.copy()
print("\n>> Final choice: StandardScaler (recommended for neural networks)")
print(f"\nAfter StandardScaler:\n{df[key_cols].describe().round(3)}\n")


# ============================================================
#  1.1.4  DATA SPLITTING  (70% train | 15% val | 15% test)
# ============================================================

print("=" * 50)
print("  STEP 4 — DATA SPLITTING")
print("=" * 50)

df = df.sort_values("Date").reset_index(drop=True)

n = len(df)
train_end = int(n * 0.70)
val_end   = int(n * 0.85)

df_train = df.iloc[:train_end]
df_val   = df.iloc[train_end:val_end]
df_test  = df.iloc[val_end:]

print(f"Total rows  : {n}")
print(f"Train set   : {len(df_train)} rows  ({len(df_train)/n*100:.1f}%)")
print(f"Val set     : {len(df_val)}  rows  ({len(df_val)/n*100:.1f}%)")
print(f"Test set    : {len(df_test)}  rows  ({len(df_test)/n*100:.1f}%)")

# ============================================================
#  SAVE OUTPUTS
# ============================================================

df_train.to_csv("outputs/train.csv",                   index=False)
df_val.to_csv(  "outputs/val.csv",                     index=False)
df_test.to_csv( "outputs/test.csv",                    index=False)
df.to_csv(      "outputs/weather_preprocessed.csv",    index=False)

print("\n>> Saved:")
print("   outputs/weather_preprocessed.csv")
print("   outputs/train.csv")
print("   outputs/val.csv")
print("   outputs/test.csv")

# ============================================================
#  VISUALIZATION — Compare scalers
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Normalization Comparison — Temperature", fontsize=14)

axes[0].hist(df_standard["Temperature"], bins=50, color="steelblue")
axes[0].set_title("StandardScaler")
axes[0].set_xlabel("Value")

axes[1].hist(df_minmax["Temperature"], bins=50, color="darkorange")
axes[1].set_title("MinMaxScaler")
axes[1].set_xlabel("Value")

axes[2].hist(df_robust["Temperature"], bins=50, color="green")
axes[2].set_title("RobustScaler")
axes[2].set_xlabel("Value")

plt.tight_layout()
plt.savefig("outputs/normalization_comparison.png", dpi=150)
plt.show()
print("\n>> Plot saved to outputs/normalization_comparison.png")

print("\n" + "=" * 50)
print("  PREPROCESSING COMPLETE!")
print("=" * 50)