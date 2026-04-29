"""
K-Means Clustering on Preprocessed Weather Data
Master 1 WIA - Data Mining TP1 - Unsupervised Learning
Clustering weather patterns using meteorological features
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("  K-MEANS CLUSTERING ON PREPROCESSED WEATHER DATA")
print("="*70)

# ============================================================
#  LOAD PREPROCESSED DATA
# ============================================================

print("\n[*] Loading preprocessed data...")
df_train = pd.read_csv("outputs/train.csv")
df_val = pd.read_csv("outputs/val.csv")
df_test = pd.read_csv("outputs/test.csv")

print(f"Train set: {df_train.shape[0]} samples")
print(f"Val set:   {df_val.shape[0]} samples")
print(f"Test set:  {df_test.shape[0]} samples")

# Combine all data for clustering
df = pd.concat([df_train, df_val, df_test], ignore_index=True)
print(f"\nTotal dataset for clustering: {df.shape[0]} samples")

# ============================================================
#  FEATURE ENGINEERING: Add temporal features
# ============================================================

print("\n[*] Adding temporal features for clustering...")

def add_temporal_features(data):
    """Extract temporal features from Date column"""
    data = data.copy()
    data["Date"] = pd.to_datetime(data["Date"], utc=True, errors='coerce')
    data["Date"] = data["Date"].dt.tz_localize(None)
    data["DayOfYear"] = data["Date"].dt.dayofyear / 365.0
    data["Month"] = data["Date"].dt.month / 12.0
    data["Hour"] = data["Date"].dt.hour / 24.0
    return data.drop(columns=["Date"])

df = add_temporal_features(df)

# Select features for clustering
features = ["Temperature", "WindSpeed", "Humidity", "DayOfYear", "Month", "Hour"]
X = df[features].copy()

print(f"Features for clustering: {features}")
print(f"Data shape: {X.shape}")

# ============================================================
#  DATA NORMALIZATION
# ============================================================

print("\n[*] Normalizing features for K-means...")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=features)

print(f"Scaled data shape: {X_scaled.shape}")
print(f"Mean of scaled features: {X_scaled.mean().round(4).to_dict()}")
print(f"Std of scaled features: {X_scaled.std().round(4).to_dict()}")

# ============================================================
#  ELBOW METHOD: Find optimal number of clusters
# ============================================================

print("\n" + "="*70)
print("  STEP 1: FINDING OPTIMAL NUMBER OF CLUSTERS (ELBOW METHOD)")
print("="*70)

print("\n[*] Computing inertia for different K values...")

inertias = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    print(f"  Computing K={k}...", end=" ")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    
    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, kmeans.labels_)
    
    inertias.append(inertia)
    silhouette_scores.append(silhouette)
    
    print(f"Inertia: {inertia:.2f}, Silhouette: {silhouette:.4f}")

# Plot elbow curve
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Inertia plot
axes[0].plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
axes[0].set_xlabel('Number of Clusters (K)', fontsize=12)
axes[0].set_ylabel('Inertia (Within-cluster sum of squares)', fontsize=12)
axes[0].set_title('Elbow Method - Inertia', fontsize=13, fontweight='bold')
axes[0].grid(True, alpha=0.3)
axes[0].set_xticks(K_range)

# Silhouette score plot
axes[1].plot(K_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
axes[1].set_xlabel('Number of Clusters (K)', fontsize=12)
axes[1].set_ylabel('Silhouette Score', fontsize=12)
axes[1].set_title('Silhouette Score vs Number of Clusters', fontsize=13, fontweight='bold')
axes[1].grid(True, alpha=0.3)
axes[1].set_xticks(K_range)

plt.tight_layout()
plt.savefig('outputs/elbow_method.png', dpi=300, bbox_inches='tight')
print("\n[✓] Saved: outputs/elbow_method.png")

# Find optimal K (highest silhouette score)
optimal_k = K_range[np.argmax(silhouette_scores)]
print(f"\n[★] Optimal number of clusters: K={optimal_k} (Silhouette: {max(silhouette_scores):.4f})")

# ============================================================
#  APPLY K-MEANS CLUSTERING
# ============================================================

print("\n" + "="*70)
print(f"  STEP 2: APPLYING K-MEANS WITH K={optimal_k}")
print("="*70)

print(f"\n[*] Training K-Means with K={optimal_k}...")

kmeans_final = KMeans(
    n_clusters=optimal_k,
    random_state=42,
    n_init=10,
    max_iter=300
)

kmeans_final.fit(X_scaled)
clusters = kmeans_final.labels_

print(f"[✓] K-Means training complete!")
print(f"\nCluster distribution:")
print(pd.Series(clusters).value_counts().sort_index())

# ============================================================
#  CLUSTERING EVALUATION METRICS
# ============================================================

print("\n" + "="*70)
print("  STEP 3: CLUSTERING EVALUATION METRICS")
print("="*70)

# Silhouette Score
silhouette = silhouette_score(X_scaled, clusters)
print(f"\n[*] Silhouette Score: {silhouette:.4f}")
print(f"    Range: [-1, 1] | Higher is better")
print(f"    Interpretation: {silhouette:.4f} = ", end="")
if silhouette > 0.7:
    print("Strong clustering")
elif silhouette > 0.5:
    print("Reasonable clustering")
else:
    print("Weak clustering")

# Davies-Bouldin Score
davies_bouldin = davies_bouldin_score(X_scaled, clusters)
print(f"\n[*] Davies-Bouldin Score: {davies_bouldin:.4f}")
print(f"    Range: [0, ∞] | Lower is better")
print(f"    Interpretation: {davies_bouldin:.4f} = ", end="")
if davies_bouldin < 1:
    print("Excellent separation")
elif davies_bouldin < 2:
    print("Good separation")
else:
    print("Overlapping clusters")

# Calinski-Harabasz Score
calinski = calinski_harabasz_score(X_scaled, clusters)
print(f"\n[*] Calinski-Harabasz Score: {calinski:.4f}")
print(f"    Range: [0, ∞] | Higher is better")
print(f"    Interpretation: Dense and well-separated clusters")

# Inertia
inertia = kmeans_final.inertia_
print(f"\n[*] Inertia (Within-cluster sum of squares): {inertia:.4f}")
print(f"    Lower indicates tighter clustering")

# ============================================================
#  CLUSTER ANALYSIS
# ============================================================

print("\n" + "="*70)
print("  STEP 4: CLUSTER ANALYSIS")
print("="*70)

# Add cluster labels to original data
df_clustered = X.copy()
df_clustered['Cluster'] = clusters

print("\n[*] Cluster Centers (in original scale):")
centers_original = scaler.inverse_transform(kmeans_final.cluster_centers_)
centers_df = pd.DataFrame(centers_original, columns=features)

for i in range(optimal_k):
    print(f"\nCluster {i}:")
    print(f"  Temperature:  {centers_df.loc[i, 'Temperature']:.2f}°C")
    print(f"  Wind Speed:   {centers_df.loc[i, 'WindSpeed']:.2f} km/h")
    print(f"  Humidity:     {centers_df.loc[i, 'Humidity']:.2f}")
    print(f"  Day of Year:  {centers_df.loc[i, 'DayOfYear']:.4f}")
    print(f"  Month:        {centers_df.loc[i, 'Month']:.4f}")
    print(f"  Hour:         {centers_df.loc[i, 'Hour']:.4f}")

# Cluster statistics
print("\n[*] Cluster Statistics:")
for i in range(optimal_k):
    cluster_data = df_clustered[df_clustered['Cluster'] == i]
    print(f"\nCluster {i}: {len(cluster_data)} samples ({len(cluster_data)/len(df_clustered)*100:.2f}%)")
    print(f"  Avg Temperature:  {cluster_data['Temperature'].mean():.2f}°C")
    print(f"  Avg Wind Speed:   {cluster_data['WindSpeed'].mean():.2f} km/h")
    print(f"  Avg Humidity:     {cluster_data['Humidity'].mean():.2f}")

# ============================================================
#  VISUALIZATION: CLUSTER DISTRIBUTION
# ============================================================

print("\n[*] Creating visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

feature_pairs = [
    ('Temperature', 'Humidity'),
    ('Temperature', 'WindSpeed'),
    ('WindSpeed', 'Humidity'),
    ('Temperature', 'Hour'),
    ('DayOfYear', 'Hour'),
    ('Temperature', 'DayOfYear')
]

colors = plt.cm.Set3(np.linspace(0, 1, optimal_k))

for idx, (feat1, feat2) in enumerate(feature_pairs):
    ax = axes[idx // 3, idx % 3]
    
    for cluster in range(optimal_k):
        cluster_mask = clusters == cluster
        ax.scatter(
            X[feat1][cluster_mask],
            X[feat2][cluster_mask],
            label=f'Cluster {cluster}',
            alpha=0.6,
            s=20,
            color=colors[cluster]
        )
    
    # Plot cluster centers
    for i, center in enumerate(centers_original):
        center_feat1_idx = features.index(feat1)
        center_feat2_idx = features.index(feat2)
        ax.scatter(
            center[center_feat1_idx],
            center[center_feat2_idx],
            marker='X',
            s=300,
            edgecolors='black',
            linewidths=2,
            color=colors[i],
            zorder=5
        )
    
    ax.set_xlabel(feat1, fontsize=11)
    ax.set_ylabel(feat2, fontsize=11)
    ax.set_title(f'{feat1} vs {feat2}', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig('outputs/kmeans_clusters_visualization.png', dpi=300, bbox_inches='tight')
print("[✓] Saved: outputs/kmeans_clusters_visualization.png")

# ============================================================
#  VISUALIZATION: CLUSTER SIZE DISTRIBUTION
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Cluster sizes
cluster_sizes = pd.Series(clusters).value_counts().sort_index()
colors_bar = plt.cm.Set3(np.linspace(0, 1, optimal_k))

axes[0].bar(range(optimal_k), [cluster_sizes[i] for i in range(optimal_k)], 
            color=colors_bar, edgecolor='black', linewidth=1.5)
axes[0].set_xlabel('Cluster', fontsize=12)
axes[0].set_ylabel('Number of Samples', fontsize=12)
axes[0].set_title('Cluster Size Distribution', fontsize=13, fontweight='bold')
axes[0].set_xticks(range(optimal_k))
axes[0].grid(axis='y', alpha=0.3)

# Add value labels on bars
for i, v in enumerate([cluster_sizes[i] for i in range(optimal_k)]):
    axes[0].text(i, v + 100, str(v), ha='center', va='bottom', fontsize=11, fontweight='bold')

# Cluster percentages
percentages = [cluster_sizes[i]/len(clusters)*100 for i in range(optimal_k)]
axes[1].pie(percentages, labels=[f'Cluster {i}' for i in range(optimal_k)],
            autopct='%1.1f%%', colors=colors_bar, startangle=90,
            textprops={'fontsize': 11})
axes[1].set_title('Cluster Distribution (%)', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/kmeans_cluster_sizes.png', dpi=300, bbox_inches='tight')
print("[✓] Saved: outputs/kmeans_cluster_sizes.png")

# ============================================================
#  VISUALIZATION: FEATURE IMPORTANCE BY CLUSTER
# ============================================================

fig, ax = plt.subplots(figsize=(12, 6))

centers_normalized = kmeans_final.cluster_centers_
centers_normalized_df = pd.DataFrame(centers_normalized, columns=features)

centers_normalized_df.T.plot(kind='bar', ax=ax, color=colors_bar, width=0.8)
ax.set_xlabel('Features', fontsize=12)
ax.set_ylabel('Normalized Value', fontsize=12)
ax.set_title('Cluster Centers - Feature Values (Normalized)', fontsize=13, fontweight='bold')
ax.legend([f'Cluster {i}' for i in range(optimal_k)], fontsize=10)
ax.grid(axis='y', alpha=0.3)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('outputs/kmeans_cluster_centers.png', dpi=300, bbox_inches='tight')
print("[✓] Saved: outputs/kmeans_cluster_centers.png")

# ============================================================
#  SAVE CLUSTERING RESULTS
# ============================================================

print("\n[*] Saving clustering results...")

# Save clustered data
df_clustered.to_csv('outputs/kmeans_clustered_data.csv', index=False)
print("[✓] Saved: outputs/kmeans_clustered_data.csv")

# Save cluster centers
centers_df.to_csv('outputs/kmeans_cluster_centers.csv', index=False)
print("[✓] Saved: outputs/kmeans_cluster_centers.csv")

# Save clustering report
report_data = {
    'Metric': [
        'Number of Clusters',
        'Silhouette Score',
        'Davies-Bouldin Score',
        'Calinski-Harabasz Score',
        'Inertia'
    ],
    'Value': [
        optimal_k,
        silhouette,
        davies_bouldin,
        calinski,
        inertia
    ]
}

report_df = pd.DataFrame(report_data)
report_df.to_csv('outputs/kmeans_evaluation_metrics.csv', index=False)
print("[✓] Saved: outputs/kmeans_evaluation_metrics.csv")

# ============================================================
#  SUMMARY
# ============================================================

print("\n" + "="*70)
print("  K-MEANS CLUSTERING - COMPLETE")
print("="*70)

print(f"""
Summary:
- Total samples clustered: {len(df_clustered):,}
- Optimal number of clusters: K={optimal_k}
- Features used: {', '.join(features)}

Performance Metrics:
- Silhouette Score:       {silhouette:.4f} (Higher is better)
- Davies-Bouldin Score:   {davies_bouldin:.4f} (Lower is better)
- Calinski-Harabasz Score: {calinski:.4f} (Higher is better)
- Inertia:                {inertia:.4f}

Cluster Sizes:
""")

for i in range(optimal_k):
    size = cluster_sizes[i]
    pct = size / len(clusters) * 100
    print(f"  Cluster {i}: {size:,} samples ({pct:.2f}%)")

print(f"""
Outputs saved to outputs/ directory:
- kmeans_clustered_data.csv
- kmeans_cluster_centers.csv
- kmeans_evaluation_metrics.csv
- elbow_method.png
- kmeans_clusters_visualization.png
- kmeans_cluster_sizes.png
- kmeans_cluster_centers.png
""")

print("[✓] K-Means clustering completed successfully!")
