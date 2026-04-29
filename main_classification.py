"""
Weather Condition Classification Model
Master 1 WIA - Data Mining TP1 - Classification Task
Predicting weather conditions (Sunny, Rainy, Cloudy, Snowy, etc.) from meteorological features
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, 
    precision_score, recall_score, f1_score
)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("  WEATHER CONDITION CLASSIFICATION MODEL")
print("="*70)

# ============================================================
#  LOAD ORIGINAL DATA WITH WEATHER CONDITION
# ============================================================

print("\n[*] Loading original data with weather conditions...")
df = pd.read_csv("data/weatherHistory.csv")
print(f"Original dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# ============================================================
#  DATA PREPARATION
# ============================================================

print("\n[*] Preparing data for classification...")

# Extract date and weather features
df["Date"] = pd.to_datetime(df["Formatted Date"], utc=True, errors='coerce')
df["Date"] = df["Date"].dt.tz_localize(None)  # Remove timezone info
df["DayOfYear"] = df["Date"].dt.dayofyear / 365.0
df["Month"] = df["Date"].dt.month / 12.0
df["Hour"] = df["Date"].dt.hour / 24.0

# Select features
features = ["Temperature (C)", "Wind Speed (km/h)", "Humidity", "Visibility (km)", 
            "DayOfYear", "Month", "Hour"]

# Target: Weather Summary
target = "Summary"

# Remove rows with missing values in features or target
df_clean = df[features + [target]].dropna()

# Sample data to speed up training (use 30% of data)
df_clean = df_clean.sample(frac=0.3, random_state=42)

print(f"Clean dataset shape: {df_clean.shape}")

# Display weather conditions distribution
print(f"\nWeather Conditions Distribution:")
print(df_clean[target].value_counts())

# ============================================================
#  CREATE WEATHER CATEGORIES
# ============================================================

print("\n[*] Categorizing weather conditions...")

# Define mapping for weather categories
weather_categories = {
    'Sunny': 'Clear',
    'Rainy': ['Rain', 'Drizzle'],
    'Cloudy': ['Cloudy', 'Mostly Cloudy', 'Partly Cloudy', 'Overcast'],
    'Snowy': ['Snow', 'Sleet'],
    'Foggy': 'Fog',
    'Stormy': ['Thunderstorm', 'Windy']
}

def categorize_weather(summary):
    """Categorize weather summary into main weather types"""
    for category, keywords in weather_categories.items():
        if isinstance(keywords, str):
            if keywords.lower() in summary.lower():
                return category
        else:
            for keyword in keywords:
                if keyword.lower() in summary.lower():
                    return category
    return 'Other'

df_clean['WeatherCategory'] = df_clean[target].apply(categorize_weather)

print("\nCategorized Weather Distribution:")
print(df_clean['WeatherCategory'].value_counts())

# ============================================================
#  PREPARE FEATURES AND TARGET FOR CLASSIFICATION
# ============================================================

print("\n[*] Preparing features and labels...")

X = df_clean[features].copy()
y = df_clean['WeatherCategory'].copy()

# Normalize features to [0, 1]
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X_normalized = scaler.fit_transform(X)
X_normalized = pd.DataFrame(X_normalized, columns=features)

print(f"Features shape: {X_normalized.shape}")
print(f"Target classes: {sorted(y.unique())}")
print(f"Class distribution:\n{y.value_counts()}")

# ============================================================
#  TRAIN-TEST SPLIT
# ============================================================

print("\n[*] Splitting data into train/validation/test sets...")

# 70% train, 15% val, 15% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X_normalized, y, test_size=0.15, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=(0.15/0.85), random_state=42, stratify=y_temp
)

print(f"Train set: {X_train.shape[0]} samples")
print(f"Val set:   {X_val.shape[0]} samples")
print(f"Test set:  {X_test.shape[0]} samples")

# ============================================================
#  MODEL 1: RANDOM FOREST CLASSIFIER
# ============================================================

print("\n" + "="*70)
print("  MODEL 1: RANDOM FOREST CLASSIFIER")
print("="*70)

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
    verbose=0
)

print("[*] Training Random Forest Classifier...")
rf_model.fit(X_train, y_train)
print("[✓] Training complete!")

# Predictions
y_pred_rf = rf_model.predict(X_test)
y_pred_val_rf = rf_model.predict(X_val)

# Evaluation
acc_rf = accuracy_score(y_test, y_pred_rf)
prec_rf = precision_score(y_test, y_pred_rf, average='weighted', zero_division=0)
rec_rf = recall_score(y_test, y_pred_rf, average='weighted', zero_division=0)
f1_rf = f1_score(y_test, y_pred_rf, average='weighted', zero_division=0)

print(f"\n[✓] Random Forest Results:")
print(f"  - Accuracy:  {acc_rf:.4f}")
print(f"  - Precision: {prec_rf:.4f}")
print(f"  - Recall:    {rec_rf:.4f}")
print(f"  - F1-Score:  {f1_rf:.4f}")

print(f"\n[*] Classification Report (Random Forest):")
print(classification_report(y_test, y_pred_rf))

# ============================================================
#  MODEL 2: DECISION TREE CLASSIFIER
# ============================================================

print("\n" + "="*70)
print("  MODEL 2: DECISION TREE CLASSIFIER")
print("="*70)

dt_model = DecisionTreeClassifier(
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

print("[*] Training Decision Tree Classifier...")
dt_model.fit(X_train, y_train)
print("[✓] Training complete!")

# Predictions
y_pred_dt = dt_model.predict(X_test)
y_pred_val_dt = dt_model.predict(X_val)

# Evaluation
acc_dt = accuracy_score(y_test, y_pred_dt)
prec_dt = precision_score(y_test, y_pred_dt, average='weighted', zero_division=0)
rec_dt = recall_score(y_test, y_pred_dt, average='weighted', zero_division=0)
f1_dt = f1_score(y_test, y_pred_dt, average='weighted', zero_division=0)

print(f"\n[✓] Decision Tree Results:")
print(f"  - Accuracy:  {acc_dt:.4f}")
print(f"  - Precision: {prec_dt:.4f}")
print(f"  - Recall:    {rec_dt:.4f}")
print(f"  - F1-Score:  {f1_dt:.4f}")

print(f"\n[*] Classification Report (Decision Tree):")
print(classification_report(y_test, y_pred_dt))

# ============================================================
#  MODEL 3: LOGISTIC REGRESSION (BASELINE)
# ============================================================

print("\n" + "="*70)
print("  MODEL 3: LOGISTIC REGRESSION (Baseline)")
print("="*70)

lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    n_jobs=-1
)

print("[*] Training Logistic Regression...")
lr_model.fit(X_train, y_train)
print("[✓] Training complete!")

# Predictions
y_pred_lr = lr_model.predict(X_test)
y_pred_val_lr = lr_model.predict(X_val)

# Evaluation
acc_lr = accuracy_score(y_test, y_pred_lr)
prec_lr = precision_score(y_test, y_pred_lr, average='weighted', zero_division=0)
rec_lr = recall_score(y_test, y_pred_lr, average='weighted', zero_division=0)
f1_lr = f1_score(y_test, y_pred_lr, average='weighted', zero_division=0)

print(f"\n[✓] Logistic Regression Results:")
print(f"  - Accuracy:  {acc_lr:.4f}")
print(f"  - Precision: {prec_lr:.4f}")
print(f"  - Recall:    {rec_lr:.4f}")
print(f"  - F1-Score:  {f1_lr:.4f}")

print(f"\n[*] Classification Report (Logistic Regression):")
print(classification_report(y_test, y_pred_lr))

# ============================================================
#  MODEL COMPARISON
# ============================================================

print("\n" + "="*70)
print("  MODEL COMPARISON")
print("="*70)

comparison = pd.DataFrame({
    'Model': ['Random Forest', 'Decision Tree', 'Logistic Regression'],
    'Accuracy': [acc_rf, acc_dt, acc_lr],
    'Precision': [prec_rf, prec_dt, prec_lr],
    'Recall': [rec_rf, rec_dt, rec_lr],
    'F1-Score': [f1_rf, f1_dt, f1_lr]
})

print("\n" + comparison.to_string(index=False))

best_model_idx = comparison['Accuracy'].idxmax()
best_model_name = comparison.loc[best_model_idx, 'Model']
print(f"\n[★] Best Model: {best_model_name} (Accuracy: {comparison.loc[best_model_idx, 'Accuracy']:.4f})")

# ============================================================
#  VISUALIZATION: CONFUSION MATRICES
# ============================================================

print("\n[*] Creating visualizations...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Confusion Matrix - Random Forest
cm_rf = confusion_matrix(y_test, y_pred_rf, labels=sorted(y.unique()))
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', 
            xticklabels=sorted(y.unique()), yticklabels=sorted(y.unique()),
            ax=axes[0], cbar=False)
axes[0].set_title('Random Forest\nConfusion Matrix')
axes[0].set_ylabel('True Label')
axes[0].set_xlabel('Predicted Label')

# Confusion Matrix - Decision Tree
cm_dt = confusion_matrix(y_test, y_pred_dt, labels=sorted(y.unique()))
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Greens',
            xticklabels=sorted(y.unique()), yticklabels=sorted(y.unique()),
            ax=axes[1], cbar=False)
axes[1].set_title('Decision Tree\nConfusion Matrix')
axes[1].set_ylabel('True Label')
axes[1].set_xlabel('Predicted Label')

# Confusion Matrix - Logistic Regression
cm_lr = confusion_matrix(y_test, y_pred_lr, labels=sorted(y.unique()))
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Oranges',
            xticklabels=sorted(y.unique()), yticklabels=sorted(y.unique()),
            ax=axes[2], cbar=False)
axes[2].set_title('Logistic Regression\nConfusion Matrix')
axes[2].set_ylabel('True Label')
axes[2].set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('outputs/confusion_matrices_classification.png', dpi=300, bbox_inches='tight')
print("[✓] Saved: outputs/confusion_matrices_classification.png")

# ============================================================
#  VISUALIZATION: MODEL METRICS COMPARISON
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
for idx, metric in enumerate(metrics):
    ax = axes[idx // 2, idx % 2]
    values = comparison[metric].values
    bars = ax.bar(comparison['Model'], values, color=['#1f77b4', '#2ca02c', '#ff7f0e'])
    ax.set_ylabel(metric, fontsize=11)
    ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=10)
    
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.savefig('outputs/model_metrics_comparison_classification.png', dpi=300, bbox_inches='tight')
print("[✓] Saved: outputs/model_metrics_comparison_classification.png")

# ============================================================
#  FEATURE IMPORTANCE (Random Forest - Best Model)
# ============================================================

print("\n[*] Feature importance analysis...")

feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(f"\nFeature Importance (Random Forest):")
print(feature_importance.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(feature_importance['Feature'], feature_importance['Importance'], color='steelblue')
ax.set_xlabel('Importance Score', fontsize=12)
ax.set_title('Feature Importance for Weather Condition Classification\n(Random Forest)', 
             fontsize=13, fontweight='bold')
ax.grid(axis='x', alpha=0.3)

# Add value labels
for bar in bars:
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2.,
            f'{width:.4f}',
            ha='left', va='center', fontsize=10)

plt.tight_layout()
plt.savefig('outputs/feature_importance_classification.png', dpi=300, bbox_inches='tight')
print("[✓] Saved: outputs/feature_importance_classification.png")

# ============================================================
#  SAVE RESULTS
# ============================================================

print("\n[*] Saving results...")

results_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
    'Random Forest': [acc_rf, prec_rf, rec_rf, f1_rf],
    'Decision Tree': [acc_dt, prec_dt, rec_dt, f1_dt],
    'Logistic Regression': [acc_lr, prec_lr, rec_lr, f1_lr]
})

results_df.to_csv('outputs/classification_results.csv', index=False)
print("[✓] Saved: outputs/classification_results.csv")

# ============================================================
#  SUMMARY
# ============================================================

print("\n" + "="*70)
print("  CLASSIFICATION MODEL TRAINING - COMPLETE")
print("="*70)

print(f"""
Summary:
- Dataset: {df_clean.shape[0]} weather records
- Weather Categories: {len(y.unique())} ({', '.join(sorted(y.unique()))})
- Features: {len(features)} meteorological features
- Train/Val/Test Split: {X_train.shape[0]}/{X_val.shape[0]}/{X_test.shape[0]}

Best Model: {best_model_name}
- Accuracy:  {comparison.loc[best_model_idx, 'Accuracy']:.4f}
- Precision: {comparison.loc[best_model_idx, 'Precision']:.4f}
- Recall:    {comparison.loc[best_model_idx, 'Recall']:.4f}
- F1-Score:  {comparison.loc[best_model_idx, 'F1-Score']:.4f}

Outputs saved to outputs/ directory:
- classification_results.csv
- confusion_matrices_classification.png
- model_metrics_comparison_classification.png
- feature_importance_classification.png
""")

print("[✓] All models trained and evaluated successfully!")
