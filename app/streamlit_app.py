import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

st.title("Customer Segmentation (Clustering)")
st.write("Interactive dashboard for customer segmentation using K-Means.")


# -----------------------------
# File path
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Mall_Customers.csv")


# -----------------------------
# Load dataset
# -----------------------------
@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    return df


df = load_data(DATA_PATH)


# -----------------------------
# Data cleaning
# -----------------------------
df = df.drop_duplicates()
df = df.drop("CustomerID", axis=1)
df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("Clustering Settings")
n_clusters = st.sidebar.slider("Select number of clusters", min_value=2, max_value=10, value=5)


# -----------------------------
# Show dataset
# -----------------------------
st.subheader("Dataset Preview")
st.dataframe(df.head())


# -----------------------------
# Feature selection
# -----------------------------
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]


# -----------------------------
# Scaling
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# -----------------------------
# K-Means model
# -----------------------------
kmeans = KMeans(n_clusters=n_clusters, init="k-means++", random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)


# -----------------------------
# Cluster summary
# -----------------------------
cluster_summary = df.groupby("Cluster").mean(numeric_only=True)

st.subheader("Cluster Summary")
st.dataframe(cluster_summary)


# -----------------------------
# Cluster counts
# -----------------------------
st.subheader("Customers per Cluster")
st.bar_chart(df["Cluster"].value_counts().sort_index())


# -----------------------------
# Cluster visualization
# -----------------------------
st.subheader("Customer Segments")

centroids = kmeans.cluster_centers_
centroids_original = scaler.inverse_transform(centroids)

fig, ax = plt.subplots(figsize=(8, 5))

for cluster in range(n_clusters):
    cluster_data = df[df["Cluster"] == cluster]
    ax.scatter(
        cluster_data["Annual Income (k$)"],
        cluster_data["Spending Score (1-100)"],
        label=f"Cluster {cluster}"
    )

ax.scatter(
    centroids_original[:, 0],
    centroids_original[:, 1],
    s=200,
    c="black",
    marker="X",
    label="Centroids"
)

ax.set_title("Customer Segments")
ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score (1-100)")
ax.legend()

st.pyplot(fig)


# -----------------------------
# Final clustered dataset
# -----------------------------
st.subheader("Clustered Dataset")
st.dataframe(df)