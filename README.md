# 📈 Sales Forecasting & Demand Intelligence Dashboard

An end-to-end Machine Learning and Data Analytics project that analyzes historical retail sales data, forecasts future demand, detects sales anomalies, and segments products based on demand patterns. The project includes an interactive Streamlit dashboard for visualization and business decision-making.

---

## 📌 Project Overview

This project focuses on retail sales analytics using data science and machine learning techniques. It performs comprehensive exploratory data analysis, time-series forecasting, anomaly detection, and customer demand segmentation to generate actionable business insights.

The final solution is deployed as an interactive Streamlit dashboard that enables users to explore sales trends, forecast demand, identify anomalies, and analyze product demand clusters.

---

## 🎯 Objectives

- Analyze historical retail sales trends
- Forecast future sales using multiple forecasting models
- Compare forecasting model performance
- Detect unusual sales patterns using anomaly detection
- Segment products into demand groups using clustering
- Build an interactive dashboard for business users

---

## ✨ Features

### 📊 Sales Overview
- Total yearly sales
- Monthly sales trends
- Region-wise sales analysis
- Category-wise sales analysis
- Interactive filters

### 🔮 Sales Forecasting
- SARIMA Forecasting
- Facebook Prophet Forecasting
- XGBoost Time Series Forecasting
- Model comparison using:
  - MAE
  - RMSE
  - MAPE
- 3-month future sales prediction

### 🚨 Anomaly Detection
- Isolation Forest
- Z-Score Detection
- Weekly anomaly visualization
- Anomaly comparison report

### 🧩 Product Demand Segmentation
- K-Means Clustering
- Elbow Method
- PCA Visualization
- Demand Cluster Analysis
- Inventory Stocking Recommendations

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Streamlit
- Jupyter Notebook

---

## 📂 Dataset

**Superstore Sales Dataset**

Contains retail transaction data including:
- Order Date
- Sales
- Region
- Category
- Sub-Category
- Product Details
- Customer Information

---

## 📁 Project Structure

```text
SalesForecasting_DiyaNambiar/
│
├── app.py
├── analysis.ipynb
├── train.csv
├── requirements.txt
├── README.md
```

---

## 📈 Machine Learning Techniques

### Forecasting Models

- SARIMA
- Facebook Prophet
- XGBoost (Best Performing Model)

### Anomaly Detection

- Isolation Forest
- Z-Score Detection

### Clustering

- K-Means
- PCA Visualization

---

## 📊 Dashboard Pages

### 1️⃣ Sales Overview
- Total sales by year
- Monthly sales trends
- Region filters
- Category filters

### 2️⃣ Forecast Explorer
- Forecast by category
- Forecast by region
- Adjustable forecast horizon
- Performance metrics (MAE & RMSE)

### 3️⃣ Anomaly Report
- Isolation Forest anomalies
- Z-Score anomalies
- Weekly anomaly report

### 4️⃣ Demand Segments
- Product clusters
- PCA visualization
- Cluster-wise stocking strategies

---

## 🚀 Installation

Clone the repository

```bash
git clone <repository-url>
```

Move into the project directory

```bash
cd SalesForecasting_DiyaNambiar
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the Streamlit application

```bash
streamlit run app.py
```

---

## 📊 Results

- Performed comprehensive sales trend analysis
- Compared three forecasting approaches
- Selected XGBoost as the best-performing forecasting model
- Detected unusual sales patterns using two anomaly detection techniques
- Segmented products into demand clusters using K-Means
- Built an interactive business intelligence dashboard

---

## 🌐 Live Demo

**Streamlit App**

> Add your deployed Streamlit link here.

Example:

https://your-app-name.streamlit.app

---

## 👩‍💻 Author

**Diya Nambiar**

B.Tech Computer Science & Engineering

SRM Institute of Science and Technology

---

## 📄 License

This project was developed for academic and learning purposes.