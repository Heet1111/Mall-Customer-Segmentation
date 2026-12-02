# Mall Customer Segmentation Using Machine Learning

### A Comparative Analysis of K-Means, Agglomerative Hierarchical Clustering, and DBSCAN

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Machine%20Learning-Unsupervised-orange" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Algorithms-3-green" alt="Algorithms">
  <img src="https://img.shields.io/badge/Project-Academic%20Research-purple" alt="Academic Research">
</p>

---

## 1. Abstract

Customer segmentation is an important application of Machine Learning in retail and marketing. It enables businesses to identify customer groups based on similarities in demographic characteristics and purchasing behavior.

This research presents a comparative analysis of three unsupervised Machine Learning algorithms: K-Means Clustering, Agglomerative Hierarchical Clustering, and Density-Based Spatial Clustering of Applications with Noise (DBSCAN).

The Mall Customers dataset is used to analyze customer characteristics, particularly age, annual income, and spending score. The selected features are preprocessed and analyzed using the three clustering techniques to discover customer segments.

The algorithms are evaluated using internal clustering metrics, including Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Score. Visualizations are also used to examine cluster structures and compare the segmentation results.

The objective is to understand the strengths, limitations, and suitability of different clustering approaches for mall customer segmentation.

## 2. Introduction

In the retail industry, understanding customer behavior is essential for effective marketing and business planning.

Customers have different income levels, spending habits, and demographic characteristics. Treating all customers as a single group may limit the effectiveness of marketing strategies.

Customer segmentation addresses this challenge by dividing customers into groups with similar characteristics.

Machine Learning clustering algorithms can perform this task without requiring predefined customer categories.

This project investigates three clustering algorithms and compares their ability to identify meaningful customer groups using mall customer data.

## 3. Problem Statement

Mall businesses collect customer information such as age, annual income, and spending scores. However, manually identifying customer groups from this information can be difficult.

The problem addressed in this research is to apply unsupervised Machine Learning techniques to discover customer segments and compare the effectiveness of different clustering algorithms.

The study focuses on identifying customer groups, analyzing their characteristics, and evaluating the clustering quality of each algorithm.

## 4. Research Objectives

The main objectives of this research are:

- Analyze demographic and spending characteristics of mall customers.
- Perform exploratory data analysis to understand the dataset.
- Apply K-Means clustering for customer segmentation.
- Apply Agglomerative Hierarchical Clustering to identify hierarchical customer groups.
- Apply DBSCAN to identify density-based customer groups and potential noise observations.
- Compare the algorithms using appropriate clustering evaluation metrics.
- Visualize and interpret the resulting customer segments.
- Identify the advantages and limitations of each clustering approach.

## 5. Dataset Description

**Dataset Name:** Mall Customers Dataset

**Dataset Source:** Kaggle

**Dataset Link:**  
https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python

**Local Dataset File:** `Mall_Customers.csv`

The dataset contains customer demographic and spending information.

### Dataset Features

| Feature | Description |
|---|---|
| CustomerID | Unique customer identification number |
| Gender | Customer gender |
| Age | Customer age |
| Annual Income (k$) | Customer annual income in thousands of dollars |
| Spending Score (1–100) | Spending behavior score assigned by the mall |

### Features Used for Clustering

The analysis focuses on three numerical features:

1. Age
2. Annual Income (k$)
3. Spending Score (1–100)

The selected features represent demographic and purchasing characteristics that can help identify customer groups.

## 6. Proposed Methodology

The proposed methodology consists of the following stages:

1. Dataset Collection
2. Data Inspection
3. Exploratory Data Analysis
4. Data Preprocessing
5. Feature Selection
6. Feature Scaling
7. Clustering Algorithm Implementation
8. Parameter Tuning
9. Performance Evaluation
10. Visualization and Comparative Analysis

### Methodology Workflow

```text
             Mall Customers Dataset
                       |
                       v
               Data Inspection
                       |
                       v
             Exploratory Data Analysis
                       |
                       v
              Data Preprocessing
                       |
                       v
                 Feature Scaling
                       |
                       v
              Clustering Algorithms
                       |
          +------------+------------+
          |            |            |
          v            v            v
       K-Means    Agglomerative   DBSCAN
          |            |            |
          +------------+------------+
                       |
                       v
              Performance Evaluation
                       |
                       v
             Visualization and Analysis
                       |
                       v
                 Final Comparison
```

## 7. Machine Learning Algorithms

This research compares three unsupervised clustering algorithms.

### 7.1 K-Means Clustering

K-Means is a centroid-based clustering algorithm that divides observations into a predefined number of clusters.

It assigns each customer to the nearest cluster centroid and repeatedly updates the centroids until the assignments stabilize or the stopping condition is reached.

**Purpose in this research:**

To identify customer groups based on similarities in age, income, and spending behavior.

**Advantages:**
- Simple to understand and implement.
- Efficient for relatively small datasets.
- Produces interpretable cluster centers.

**Limitations:**
- Requires the number of clusters to be specified.
- Sensitive to initialization and outliers.
- Performs best when clusters have reasonably compact shapes.

### 7.2 Agglomerative Hierarchical Clustering

Agglomerative Hierarchical Clustering is a bottom-up clustering approach.

Initially, each customer is considered an individual cluster. The algorithm progressively merges the closest clusters based on a selected distance and linkage method.

**Purpose in this research:**

To examine hierarchical relationships between customers and identify groups with similar characteristics.

**Advantages:**
- Does not require random centroid initialization.
- Provides a hierarchical representation of clusters.
- Dendrograms help visualize cluster relationships.

**Limitations:**
- Can be computationally expensive for larger datasets.
- Results depend on the linkage method and distance metric.
- Merging decisions cannot normally be reversed.

### 7.3 DBSCAN

DBSCAN stands for Density-Based Spatial Clustering of Applications with Noise.

It groups observations based on their density and identifies observations that do not belong to sufficiently dense regions as noise.

**Purpose in this research:**

To identify density-based customer groups and detect potentially unusual customer observations.

**Advantages:**
- Does not require a predefined number of clusters.
- Can identify noise observations.
- Can discover clusters with irregular shapes.

**Limitations:**
- Sensitive to parameter selection.
- Can struggle with clusters having different densities.
- Performance depends on the distance metric and feature scaling.

## 8. Experimental Setup

The experiments are performed using Python and commonly used Machine Learning libraries.

### Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Dataset manipulation |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Clustering and evaluation |
| SciPy | Hierarchical clustering support |

### Data Preprocessing

The preprocessing stage includes:

- Loading and inspecting the dataset.
- Checking missing values and duplicate records.
- Selecting relevant numerical features.
- Applying feature scaling where appropriate.
- Preparing the data for clustering.

Feature scaling is important because the algorithms use distances, and features with larger numerical ranges can otherwise dominate the clustering process.

## 9. Evaluation Metrics

Since this is an unsupervised learning problem, clustering quality is evaluated using internal evaluation metrics rather than classification accuracy.

### 9.1 Silhouette Score

Measures how similar a customer is to its own cluster compared with other clusters.

- Range: -1 to +1.
- Higher values generally indicate better-separated and more cohesive clusters.

### 9.2 Davies-Bouldin Index

Measures the average similarity between clusters.

- Lower values generally indicate better separation between clusters.
- A value closer to zero is generally preferred.

### 9.3 Calinski-Harabasz Score

Measures the ratio of between-cluster dispersion to within-cluster dispersion.

- Higher values generally indicate more distinct clusters.

**Important:** These metrics are meaningful only when their mathematical requirements are satisfied. DBSCAN noise observations must be handled consistently, and metric calculations should be documented.

## 10. Results and Visualizations

The project generates seven visualizations to support exploratory analysis, algorithm tuning, and customer segmentation.

All generated figures are stored in the `figures/` directory.

### 10.1 Exploratory Data Analysis

#### Figure 1 – Feature Distribution Analysis

![Feature Distributions](figures/fig1_eda_distributions.png)

**File:** `figures/fig1_eda_distributions.png`

Displays the distributions of selected customer features and helps understand the characteristics of the dataset.

#### Figure 2 – Correlation Heatmap

![Correlation Heatmap](figures/fig2_correlation_heatmap.png)

**File:** `figures/fig2_correlation_heatmap.png`

Illustrates the correlation relationships between numerical features.

### 10.2 Algorithm Analysis

#### Figure 3 – K-Means Parameter Tuning

![K-Means Tuning](figures/fig3_kmeans_tuning.png)

**File:** `figures/fig3_kmeans_tuning.png`

Visualizes the analysis used to select a suitable number of clusters for K-Means.

#### Figure 4 – Agglomerative Hierarchical Clustering Dendrogram

![Dendrogram](figures/fig4_dendrogram.png)

**File:** `figures/fig4_dendrogram.png`

Illustrates how individual customer observations are progressively merged into hierarchical groups.

#### Figure 5 – DBSCAN K-Distance Graph

![DBSCAN K-Distance](figures/fig5_dbscan_kdistance.png)

**File:** `figures/fig5_dbscan_kdistance.png`

Helps investigate a suitable neighborhood distance parameter for DBSCAN.

### 10.3 Customer Segmentation

#### Figure 6 – Two-Dimensional Clustering Comparison

![2D Clustering Comparison](figures/fig6_2d_clusters_comparison.png)

**File:** `figures/fig6_2d_clusters_comparison.png`

Provides a visual comparison of customer group assignments produced by the clustering algorithms.

#### Figure 7 – Three-Dimensional K-Means Clustering

![3D K-Means Clusters](figures/fig7_3d_kmeans_clusters.png)

**File:** `figures/fig7_3d_kmeans_clusters.png`

Displays K-Means customer segments using three dimensions: age, annual income, and spending score.

### 10.4 Quantitative Model Comparison

The final experiment will compare the three algorithms using the following metrics:

| Algorithm | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Score |
|---|---|---|---|
| K-Means | To be measured | To be measured | To be measured |
| Agglomerative | To be measured | To be measured | To be measured |
| DBSCAN | To be measured | To be measured | To be measured |

Actual values will be inserted after validating the experimental implementation.

No algorithm will be declared the best without considering the metric results, parameter settings, cluster structure, and DBSCAN noise handling.

## 11. Project Structure

```text
Mall-Customer-Segmentation/
│
├── mall_clustering_research.py
├── Mall_Customers.csv
├── requirements.txt
├── README.md
├── .gitignore
│
└── figures/
    ├── fig1_eda_distributions.png
    ├── fig2_correlation_heatmap.png
    ├── fig3_kmeans_tuning.png
    ├── fig4_dendrogram.png
    ├── fig5_dbscan_kdistance.png
    ├── fig6_2d_clusters_comparison.png
    └── fig7_3d_kmeans_clusters.png
```

## 12. Installation and Execution

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd Mall-Customer-Segmentation
```

### Step 3: Create a Virtual Environment

```bash
python3 -m venv venv
```

### Step 4: Activate the Virtual Environment

For macOS and Linux:

```bash
source venv/bin/activate
```

For Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 6: Run the Project

```bash
python3 mall_clustering_research.py
```

The program will execute the analysis and generate the visualizations according to the implementation.

## 13. Limitations

- The dataset contains a limited number of customer records.
- The results depend on feature selection and preprocessing.
- Different clustering algorithms may produce different group structures.
- K-Means requires a predefined number of clusters.
- DBSCAN is sensitive to its density parameters.
- The dataset may not represent all mall customers or real-world shopping behavior.
- Internal clustering metrics do not necessarily establish the practical business value of a segment.

## 14. Future Scope

Possible future improvements include:

- Incorporating additional customer attributes.
- Testing additional clustering techniques.
- Exploring alternative distance metrics.
- Evaluating stability across different parameter settings.
- Validating the segments using additional customer datasets.
- Developing an interactive customer segmentation dashboard.
- Investigating how the discovered segments can support targeted marketing strategies.

## 15. Team Members

**B.Tech in Computer Science and Engineering – Cybersecurity**

**Karnavati University**  
Gandhinagar, Gujarat, India

| No. | Name |
|---|---|
| 1 | Heet Asodia |
| 2 | Kavya Patel |
| 3 | Vatsal Jani |

## 16. References

1. Mall Customer Segmentation Dataset. Kaggle. Available at: https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python

2. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

3. Scikit-learn Documentation. Available at: https://scikit-learn.org/stable/

4. Python Documentation. Available at: https://docs.python.org/3/

5. SciPy Documentation. Available at: https://docs.scipy.org/

---

## 17. Academic Project Information

**Project Title:** Comparative Analysis of Machine Learning Clustering Algorithms for Mall Customer Segmentation

**Project Type:** Machine Learning Research Project

**Learning Approach:** Unsupervised Learning

**Algorithms:** K-Means, Agglomerative Hierarchical Clustering, DBSCAN

**Institution:** Karnavati University, Gandhinagar, Gujarat, India

**Contributors:** Heet Asodia, Kavya Patel, Vatsal Jani

---

*This repository contains the implementation and supporting visualizations for an academic Machine Learning research project.*
