import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# -----------------------------
# 1. File paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Mall_Customers.csv")
OUTPUT_CLUSTERED_PATH = os.path.join(BASE_DIR, "data", "customers_clustered.csv")
OUTPUT_SUMMARY_PATH = os.path.join(BASE_DIR, "data", "cluster_summary.csv")
PLOT_PATH = os.path.join(BASE_DIR, "data", "customer_segments.png")


# -----------------------------
# 2. Load dataset
# -----------------------------
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully.\n")
print(df.head())
print("\nShape:", df.shape)


# -----------------------------
# 3. Data cleaning
# -----------------------------
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

df = df.drop_duplicates()

df = df.drop("CustomerID", axis=1)

df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})

print("\nCleaned dataset preview:\n")
print(df.head())


# -----------------------------
# 4. Feature selection
# -----------------------------
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]


# -----------------------------
# 5. Feature scaling
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# -----------------------------
# 6. Elbow method
# -----------------------------
inertia = []

for k in range(1, 11):
    model = KMeans(n_clusters=k, init="k-means++", random_state=42)
    model.fit(X_scaled)
    inertia.append(model.inertia_)

plt.figure(figsize=(6, 4))
plt.plot(range(1, 11), inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.tight_layout()
plt.show()


# -----------------------------
# 7. Final K-Means model
# -----------------------------
kmeans = KMeans(n_clusters=5, init="k-means++", random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters


# -----------------------------
# 8. Cluster summary
# -----------------------------
cluster_summary = df.groupby("Cluster").mean()

print("\nCluster counts:\n")
print(df["Cluster"].value_counts())

print("\nCluster summary:\n")
print(cluster_summary)


# -----------------------------
# 9. Save outputs
# -----------------------------
df.to_csv(OUTPUT_CLUSTERED_PATH, index=False)
cluster_summary.to_csv(OUTPUT_SUMMARY_PATH)

print(f"\nClustered dataset saved at: {OUTPUT_CLUSTERED_PATH}")
print(f"Cluster summary saved at: {OUTPUT_SUMMARY_PATH}")


# -----------------------------
# 10. Cluster visualization
# -----------------------------
centroids = kmeans.cluster_centers_
centroids_original = scaler.inverse_transform(centroids)

plt.figure(figsize=(7, 5))

for cluster in range(5):
    cluster_data = df[df["Cluster"] == cluster]
    plt.scatter(
        cluster_data["Annual Income (k$)"],
        cluster_data["Spending Score (1-100)"],
        label=f"Cluster {cluster}"
    )

plt.scatter(
    centroids_original[:, 0],
    centroids_original[:, 1],
    s=200,
    c="black",
    marker="X",
    label="Centroids"
)

plt.title("Customer Segments")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.tight_layout()
plt.savefig(PLOT_PATH)
plt.show()

print(f"Cluster plot saved at: {PLOT_PATH}")