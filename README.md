# Customer Segmentation Using K-Means Clustering

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![K-Means](https://img.shields.io/badge/Machine_Learning-K--Means-F7931E)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Clustering-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Visualization-3F4F75?logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

An unsupervised machine learning project that uses K-Means clustering to group mall customers by annual income and spending score. The repository includes exploratory analysis, reusable clustering code, generated outputs, and an interactive Streamlit dashboard.

## Technologies

- Python 3.12
- pandas and NumPy
- scikit-learn
- Matplotlib, Seaborn, and Plotly
- Streamlit
- Jupyter Notebook

## Dataset

The project uses the Mall Customers dataset, which contains 200 records and the following columns:

- `CustomerID`
- `Gender`
- `Age`
- `Annual Income (k$)`
- `Spending Score (1-100)`

The clustering model uses annual income and spending score as input features.

## Customer Segments

| Cluster | Customer type |
|---|---|
| Cluster 0 | Low income – low spending |
| Cluster 1 | High income – high spending |
| Cluster 2 | Average customers |
| Cluster 3 | High income – low spending |
| Cluster 4 | Low income – high spending |

## Project Structure

```text
customer-segmentation-clustering/
|-- app/
|   `-- streamlit_app.py
|-- data/
|   |-- Mall_Customers.csv
|   |-- cluster_summary.csv
|   |-- clustering_features.csv
|   |-- customer_segmentation_3d.html
|   |-- customer_segments.png
|   |-- customers_cleaned.csv
|   `-- customers_clustered.csv
|-- notebooks/
|   `-- segmentation.ipynb
|-- src/
|   `-- clustering.py
|-- .gitignore
|-- LICENSE
|-- README.md
`-- requirements.txt
```

## Installation

```bash
git clone https://github.com/abhishek-datascience-ai/customer-segmentation-clustering.git
cd customer-segmentation-clustering
pip install -r requirements.txt
```

## Usage

Run the clustering script:

```bash
python src/clustering.py
```

Run the dashboard:

```bash
streamlit run app/streamlit_app.py
```

## License

This project is available under the MIT License. See [LICENSE](LICENSE) for details.
