# Customer Segmentation (Clustering)

## Project Overview

Customer Segmentation is an unsupervised machine learning technique used to group customers based on similar characteristics.

This project applies **K-Means Clustering** to segment customers based on their **Annual Income** and **Spending Score**.

The objective is to identify different types of customers so businesses can design **targeted marketing strategies**.

---

## Dataset

Dataset used: **Mall Customers Dataset**

Features in dataset:

| Feature                | Description                    |
| ---------------------- | ------------------------------ |
| CustomerID             | Unique ID assigned to customer |
| Gender                 | Male / Female                  |
| Age                    | Customer age                   |
| Annual Income (k$)     | Customer yearly income         |
| Spending Score (1-100) | Customer spending behavior     |

Dataset size:

* 200 rows
* 5 columns

---

## Project Structure

```
customer_segmentation_clustering
│
├── data
│   ├── Mall_Customers.csv
│   ├── customers_clustered.csv
│   ├── cluster_summary.csv
│   └── customer_segments.png
│
├── notebooks
│   └── segmentation.ipynb
│
├── src
│   └── clustering.py
│
├── app
│   └── streamlit_app.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Project Workflow

1. Dataset collection
2. Data loading
3. Data cleaning
4. Exploratory Data Analysis (EDA)
5. Feature selection
6. Feature scaling
7. Optimal cluster selection (Elbow Method)
8. K-Means clustering
9. Cluster visualization
10. Cluster analysis
11. Streamlit dashboard

---

## Machine Learning Model

Algorithm used:

**K-Means Clustering**

Steps performed:

* StandardScaler used for feature normalization
* Elbow Method used to determine optimal clusters
* Optimal number of clusters selected: **5**

---

## Customer Segments

The clustering algorithm divides customers into **five groups**:

| Cluster   | Customer Type               |
| --------- | --------------------------- |
| Cluster 0 | Low income – low spending   |
| Cluster 1 | High income – high spending |
| Cluster 2 | Average customers           |
| Cluster 3 | High income – low spending  |
| Cluster 4 | Low income – high spending  |

These segments help businesses perform **targeted marketing campaigns**.

---

## Visualization

Customer segments are visualized using:

* Scatter plots
* Cluster centroids
* 3D interactive visualization (Plotly)

---

## Streamlit Dashboard

An interactive dashboard was created using **Streamlit** to visualize clustering results.

Features:

* Dataset preview
* Cluster summary
* Customer distribution per cluster
* Cluster visualization
* Interactive cluster selection

Run the dashboard:

```
streamlit run app/streamlit_app.py
```

---

## Installation

Clone repository:

```
git clone https://github.com/abhishek-datascience-ai/customer-segmentation-clustering.git
```

Navigate to project folder:

```
cd customer-segmentation-clustering
```

Install dependencies:

```
pip install -r requirements.txt
```

Run Streamlit app:

```
streamlit run app/streamlit_app.py
```

---

## Key Learnings

* Unsupervised learning techniques
* K-Means clustering algorithm
* Feature scaling using StandardScaler
* Elbow method for optimal cluster selection
* Data visualization using Matplotlib, Seaborn and Plotly
* Building interactive ML dashboards using Streamlit
* Structuring professional machine learning projects

---

## Future Improvements

* Add more features for segmentation
* Apply hierarchical clustering
* Deploy Streamlit app on cloud
* Use larger real-world datasets
* Integrate customer recommendation system

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Plotly
* Streamlit
