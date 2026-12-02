"""
Research Project: Comparative Analysis of Machine Learning Clustering Algorithms
                  for Mall Customer Segmentation
Authors: Heet Asodia, Kavya Patel, Vatsal Jani
Institution: Dept. of CSE (Cybersecurity), UIT, Karnavati University, Gandhinagar
"""

import os
import urllib.request
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from scipy.cluster.hierarchy import dendrogram, linkage

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
os.makedirs("figures", exist_ok=True)

# ==============================================================================
# PHASE 2: DATASET LOADING & DATA VALIDATION
# ==============================================================================
DATA_FILE = "Mall_Customers.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/"
    "master/Machine%20Learning%20A-Z%20Template%20Folder/Part%204%20-%20Clustering/"
    "Section%2025%20-%20Hierarchical%20Clustering/Mall_Customers.csv"
)

if not os.path.exists(DATA_FILE):
    print(f"[INFO] Downloading {DATA_FILE} from benchmark repository...")
    urllib.request.urlretrieve(DATA_URL, DATA_FILE)

df = pd.read_csv(DATA_FILE)

# Standardize column names in case of minor Kaggle naming variations
df.columns = [
    "CustomerID",
    "Gender",
    "Age",
    "Annual_Income_k",
    "Spending_Score",
]

print("=" * 75)
print("1. DATASET VALIDATION & SUMMARY STATISTICS")
print("=" * 75)
print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print("\nMissing Values per Column:")
print(df.isnull().sum())
print(f"\nDuplicate Rows: {df.duplicated().sum()}")
print("\nDescriptive Statistics (Numerical Features):")
print(df[["Age", "Annual_Income_k", "Spending_Score"]].describe().round(2))
print("\nGender Distribution:")
print(df["Gender"].value_counts())

# ==============================================================================
# PHASE 3: DATA CLEANING, EDA & FEATURE SCALING
# ==============================================================================
# Drop CustomerID (arbitrary index) and Gender (categorical; incompatible with Euclidean metric)
df_clean = df.drop_duplicates().dropna().copy()

# EDA Figure 1: Distributions & Boxplots
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
features = ["Age", "Annual_Income_k", "Spending_Score"]
titles = ["Age (Years)", "Annual Income (k$)", "Spending Score (1-100)"]

for idx, (col, title) in enumerate(zip(features, titles)):
    sns.histplot(df_clean[col], kde=True, ax=axes[0, idx], color="#2b5c8f", bins=18)
    axes[0, idx].set_title(f"Distribution of {title}")
    axes[0, idx].set_xlabel(title)

    sns.boxplot(x=df_clean[col], ax=axes[1, idx], color="#5c9ead")
    axes[1, idx].set_title(f"Boxplot of {title}")
    axes[1, idx].set_xlabel(title)

plt.tight_layout()
plt.savefig("figures/fig1_eda_distributions.png", dpi=300)
plt.close()

# EDA Figure 2: Correlation Heatmap
plt.figure(figsize=(6, 5))
corr = df_clean[features].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
plt.title("Pearson Correlation Matrix")
plt.tight_layout()
plt.savefig("figures/fig2_correlation_heatmap.png", dpi=300)
plt.close()

# Prepare 2D (Income + Spending Score) and 3D (Age + Income + Spending Score) Feature Spaces
X_2d_raw = df_clean[["Annual_Income_k", "Spending_Score"]].values
X_3d_raw = df_clean[["Age", "Annual_Income_k", "Spending_Score"]].values

scaler_2d = StandardScaler()
X_2d = scaler_2d.fit_transform(X_2d_raw)

scaler_3d = StandardScaler()
X_3d = scaler_3d.fit_transform(X_3d_raw)


def evaluate_clustering(X, labels):
    """Computes internal clustering metrics safely (handles DBSCAN noise label -1)."""
    unique_labels = set(labels)
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    n_noise = list(labels).count(-1)

    if n_clusters < 2:
        return n_clusters, n_noise, np.nan, np.nan, np.nan

    # Evaluate on clustered points (standard practice when noise exists)
    mask = labels != -1
    if np.sum(mask) < 2 or len(set(labels[mask])) < 2:
        return n_clusters, n_noise, np.nan, np.nan, np.nan

    sil = silhouette_score(X[mask], labels[mask])
    db = davies_bouldin_score(X[mask], labels[mask])
    ch = calinski_harabasz_score(X[mask], labels[mask])
    return n_clusters, n_noise, sil, db, ch


# ==============================================================================
# PHASE 4: HYPERPARAMETER TUNING & MODEL IMPLEMENTATION (3D & 2D)
# ==============================================================================
print("\n" + "=" * 75)
print("2. HYPERPARAMETER TUNING RESULTS")
print("=" * 75)

# --- A. K-Means Tuning (k = 2 to 10) ---
wcss_3d, sil_km_3d = [], []
wcss_2d, sil_km_2d = [], []
k_range = range(2, 11)

for k in k_range:
    km3 = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)
    l3 = km3.fit_predict(X_3d)
    wcss_3d.append(km3.inertia_)
    sil_km_3d.append(silhouette_score(X_3d, l3))

    km2 = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)
    l2 = km2.fit_predict(X_2d)
    wcss_2d.append(km2.inertia_)
    sil_km_2d.append(silhouette_score(X_2d, l2))

print("\n[K-Means Sweep: 3D Space (Age, Income, Spending Score)]")
for k, w, s in zip(k_range, wcss_3d, sil_km_3d):
    print(f"  k={k:2d} | WCSS={w:7.2f} | Silhouette={s:.4f}")

print("\n[K-Means Sweep: 2D Space (Income, Spending Score)]")
for k, w, s in zip(k_range, wcss_2d, sil_km_2d):
    print(f"  k={k:2d} | WCSS={w:7.2f} | Silhouette={s:.4f}")

# Figure 3: Elbow & Silhouette Curve
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(k_range, wcss_3d, marker="o", label="3D (Age, Income, Score)", color="#1f77b4")
axes[0].plot(k_range, wcss_2d, marker="s", label="2D (Income, Score)", color="#ff7f0e")
axes[0].set_title("K-Means Elbow Method (WCSS)")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Within-Cluster Sum of Squares (Inertia)")
axes[0].legend()

axes[1].plot(k_range, sil_km_3d, marker="o", label="3D (Age, Income, Score)", color="#1f77b4")
axes[1].plot(k_range, sil_km_2d, marker="s", label="2D (Income, Score)", color="#ff7f0e")
axes[1].set_title("K-Means Silhouette Score Analysis")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].legend()

plt.tight_layout()
plt.savefig("figures/fig3_kmeans_tuning.png", dpi=300)
plt.close()

# Select best k based on Silhouette Score
best_k_3d = k_range[int(np.argmax(sil_km_3d))]
best_k_2d = k_range[int(np.argmax(sil_km_2d))]

# --- B. Agglomerative Hierarchical Clustering Tuning ---
print("\n[Agglomerative Linkage Comparison (3D Space)]")
for link_method in ["ward", "complete", "average"]:
    for k in [4, 5, 6]:
        agg = AgglomerativeClustering(n_clusters=k, linkage=link_method)
        labels = agg.fit_predict(X_3d)
        _, _, sil, db, ch = evaluate_clustering(X_3d, labels)
        print(
            f"  Linkage={link_method:8s} | k={k} | Sil={sil:.4f} | DB={db:.4f} | CH={ch:.2f}"
        )

# Figure 4: Hierarchical Dendrogram (Ward Linkage, 3D)
plt.figure(figsize=(12, 5))
Z = linkage(X_3d, method="ward")
dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90.0, leaf_font_size=10.0)
plt.title("Agglomerative Hierarchical Clustering Dendrogram (Ward Linkage - 3D Space)")
plt.xlabel("Cluster Sample Size")
plt.ylabel("Euclidean Distance (Ward)")
plt.tight_layout()
plt.savefig("figures/fig4_dendrogram.png", dpi=300)
plt.close()

# --- C. DBSCAN Grid Search & k-Distance Plot ---
# Figure 5: k-NN Distance Plot for epsilon estimation
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for idx, (X_space, name) in enumerate([(X_3d, "3D Space (MinPts=6)"), (X_2d, "2D Space (MinPts=5)")]):
    nn_k = 6 if idx == 0 else 5
    nbrs = NearestNeighbors(n_neighbors=nn_k).fit(X_space)
    distances, _ = nbrs.kneighbors(X_space)
    k_dist = np.sort(distances[:, -1])
    axes[idx].plot(k_dist, color="#2ca02c", linewidth=2)
    axes[idx].set_title(f"k-Distance Graph ({name})")
    axes[idx].set_xlabel("Data Points Sorted by Distance")
    axes[idx].set_ylabel(f"{nn_k}-NN Euclidean Distance")

plt.tight_layout()
plt.savefig("figures/fig5_dbscan_kdistance.png", dpi=300)
plt.close()

print("\n[DBSCAN Grid Search: 3D Space]")
best_dbscan_3d = None
best_db_sil_3d = -1
for eps in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
    for ms in [4, 5, 6]:
        db = DBSCAN(eps=eps, min_samples=ms)
        labels = db.fit_predict(X_3d)
        nc, nn, sil, dbi, ch = evaluate_clustering(X_3d, labels)
        if nc >= 2 and not np.isnan(sil):
            print(
                f"  eps={eps:.2f}, min_samples={ms} | Clusters={nc}, Noise={nn:2d} | Sil={sil:.4f} | DB={dbi:.4f} | CH={ch:.2f}"
            )
            if sil > best_db_sil_3d and nn < 60:
                best_db_sil_3d = sil
                best_dbscan_3d = (eps, ms)

print("\n[DBSCAN Grid Search: 2D Space]")
best_dbscan_2d = None
best_db_sil_2d = -1
for eps in [0.30, 0.35, 0.40, 0.45]:
    for ms in [4, 5, 6]:
        db = DBSCAN(eps=eps, min_samples=ms)
        labels = db.fit_predict(X_2d)
        nc, nn, sil, dbi, ch = evaluate_clustering(X_2d, labels)
        if nc >= 2 and not np.isnan(sil):
            print(
                f"  eps={eps:.2f}, min_samples={ms} | Clusters={nc}, Noise={nn:2d} | Sil={sil:.4f} | DB={dbi:.4f} | CH={ch:.2f}"
            )
            if sil > best_db_sil_2d and nn < 50:
                best_db_sil_2d = sil
                best_dbscan_2d = (eps, ms)

# ==============================================================================
# PHASE 5: FINAL MODEL COMPARISON & CLUSTER PROFILING
# ==============================================================================
print("\n" + "=" * 75)
print("3. FINAL COMPARATIVE EVALUATION TABLE (3D vs 2D)")
print("=" * 75)

# Fit final tuned models
models_3d = {
    f"K-Means (k={best_k_3d})": KMeans(
        n_clusters=best_k_3d, init="k-means++", n_init=20, random_state=42
    ).fit_predict(X_3d),
    f"Agglomerative (Ward, k={best_k_3d})": AgglomerativeClustering(
        n_clusters=best_k_3d, linkage="ward"
    ).fit_predict(X_3d),
    f"DBSCAN (eps={best_dbscan_3d[0]}, ms={best_dbscan_3d[1]})": DBSCAN(
        eps=best_dbscan_3d[0], min_samples=best_dbscan_3d[1]
    ).fit_predict(X_3d),
}

models_2d = {
    f"K-Means (k={best_k_2d})": KMeans(
        n_clusters=best_k_2d, init="k-means++", n_init=20, random_state=42
    ).fit_predict(X_2d),
    f"Agglomerative (Ward, k={best_k_2d})": AgglomerativeClustering(
        n_clusters=best_k_2d, linkage="ward"
    ).fit_predict(X_2d),
    f"DBSCAN (eps={best_dbscan_2d[0]}, ms={best_dbscan_2d[1]})": DBSCAN(
        eps=best_dbscan_2d[0], min_samples=best_dbscan_2d[1]
    ).fit_predict(X_2d),
}

print("\n--- 3D FEATURE SPACE (Age, Annual Income, Spending Score) ---")
for name, labels in models_3d.items():
    nc, nn, sil, dbi, ch = evaluate_clustering(X_3d, labels)
    print(
        f"{name:32s} | Clusters={nc} | Noise={nn:2d} | Silhouette={sil:.4f} | Davies-Bouldin={dbi:.4f} | Calinski-Harabasz={ch:.2f}"
    )

print("\n--- 2D FEATURE SPACE (Annual Income, Spending Score) ---")
for name, labels in models_2d.items():
    nc, nn, sil, dbi, ch = evaluate_clustering(X_2d, labels)
    print(
        f"{name:32s} | Clusters={nc} | Noise={nn:2d} | Silhouette={sil:.4f} | Davies-Bouldin={dbi:.4f} | Calinski-Harabasz={ch:.2f}"
    )

# Cluster Persona Profiling for Best 3D K-Means Model
df_clean["Cluster_3D_KMeans"] = models_3d[f"K-Means (k={best_k_3d})"]
df_clean["Cluster_2D_KMeans"] = models_2d[f"K-Means (k={best_k_2d})"]

print("\n" + "=" * 75)
print(f"4. CUSTOMER SEGMENT PROFILES (3D K-Means, k={best_k_3d})")
print("=" * 75)
profile_3d = (
    df_clean.groupby("Cluster_3D_KMeans")[["Age", "Annual_Income_k", "Spending_Score"]]
    .agg(["count", "mean", "std"])
    .round(2)
)
print(profile_3d)

print("\n" + "=" * 75)
print(f"5. CUSTOMER SEGMENT PROFILES (2D K-Means, k={best_k_2d})")
print("=" * 75)
profile_2d = (
    df_clean.groupby("Cluster_2D_KMeans")[["Age", "Annual_Income_k", "Spending_Score"]]
    .agg(["count", "mean", "std"])
    .round(2)
)
print(profile_2d)

# Figure 6: 2D Comparison Grid across all 3 Algorithms
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for idx, (name, labels) in enumerate(models_2d.items()):
    scatter = axes[idx].scatter(
        df_clean["Annual_Income_k"],
        df_clean["Spending_Score"],
        c=labels,
        cmap="tab10",
        s=55,
        edgecolors="k",
        alpha=0.85,
    )
    axes[idx].set_title(name)
    axes[idx].set_xlabel("Annual Income (k$)")
    axes[idx].set_ylabel("Spending Score (1-100)")

plt.tight_layout()
plt.savefig("figures/fig6_2d_clusters_comparison.png", dpi=300)
plt.close()

# Figure 7: 3D Scatter Visualization of Best K-Means Segmentation
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection="3d")
labels_3d = models_3d[f"K-Means (k={best_k_3d})"]
sc = ax.scatter(
    df_clean["Age"],
    df_clean["Annual_Income_k"],
    df_clean["Spending_Score"],
    c=labels_3d,
    cmap="tab10",
    s=60,
    edgecolors="k",
    alpha=0.9,
)
ax.set_title(f"3D Customer Segmentation via K-Means (k={best_k_3d})")
ax.set_xlabel("Age (Years)")
ax.set_ylabel("Annual Income (k$)")
ax.set_zlabel("Spending Score (1-100)")
plt.colorbar(sc, ax=ax, pad=0.1, label="Cluster ID")
plt.tight_layout()
plt.savefig("figures/fig7_3d_kmeans_clusters.png", dpi=300)
plt.close()

print("\n[SUCCESS] All 7 high-resolution figures saved to ./figures/")
