"""
Sales Forecasting & Demand Intelligence Dashboard
--------------------------------------------------
Rebuilt from analysis.ipynb into an interactive Streamlit app.

Run with:
    streamlit run app.py

Expects `train.csv` (the Superstore sales dataset) to be located either
next to this script, in the current working directory, or under a
`data/` sub-folder.
"""

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

plt.style.use("ggplot")
sns.set_theme(style="whitegrid")

st.set_page_config(
    page_title="Sales Forecasting & Demand Intelligence",
    layout="wide",
)

FEATURE_COLS = ["Lag_1", "Lag_2", "Lag_3", "Rolling_Mean_3", "Month", "Quarter", "Season"]


# ----------------------------------------------------------------------
# Data loading & feature engineering (Task 1 of the notebook)
# ----------------------------------------------------------------------
def _find_data_path():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        "train.csv",
        os.path.join(here, "train.csv"),
        os.path.join(here, "data", "train.csv"),
        os.path.join(os.getcwd(), "train.csv"),
        os.path.join(os.getcwd(), "data", "train.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


@st.cache_data(show_spinner="Loading and preparing sales data...")
def load_data():
    path = _find_data_path()
    if path is None:
        return None

    sales = pd.read_csv(path)

    # Parse dates (dd/mm/YYYY as in the notebook)
    sales["Order Date"] = pd.to_datetime(sales["Order Date"], format="%d/%m/%Y", errors="coerce")
    if "Ship Date" in sales.columns:
        sales["Ship Date"] = pd.to_datetime(sales["Ship Date"], format="%d/%m/%Y", errors="coerce")

    sales = sales.dropna(subset=["Order Date"])

    # Time-based feature engineering
    sales["Year"] = sales["Order Date"].dt.year
    sales["Month"] = sales["Order Date"].dt.month
    sales["Month Name"] = sales["Order Date"].dt.month_name()
    sales["Quarter"] = sales["Order Date"].dt.quarter

    def get_season(month):
        if month in [12, 1, 2]:
            return "Winter"
        elif month in [3, 4, 5]:
            return "Spring"
        elif month in [6, 7, 8]:
            return "Summer"
        else:
            return "Autumn"

    sales["Season"] = sales["Month"].apply(get_season)

    if "Ship Date" in sales.columns:
        sales["Shipping Days"] = (sales["Ship Date"] - sales["Order Date"]).dt.days

    return sales


MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


# ----------------------------------------------------------------------
# Forecasting helpers (Task 3: SARIMA / Prophet / XGBoost -> best = XGBoost)
# ----------------------------------------------------------------------
def _build_monthly_features(segment_df):
    monthly = (
        segment_df
        .groupby(pd.Grouper(key="Order Date", freq="ME"))["Sales"]
        .sum()
        .to_frame()
    )

    monthly["Lag_1"] = monthly["Sales"].shift(1)
    monthly["Lag_2"] = monthly["Sales"].shift(2)
    monthly["Lag_3"] = monthly["Sales"].shift(3)
    monthly["Rolling_Mean_3"] = monthly["Sales"].shift(1).rolling(3).mean()
    monthly["Month"] = monthly.index.month
    monthly["Quarter"] = monthly.index.quarter
    monthly["Season"] = (monthly["Month"] % 12 + 3) // 3

    return monthly


@st.cache_data(show_spinner="Training XGBoost model...")
def train_and_forecast(segment_df, n_months):
    """Fit the notebook's XGBoost model on a segment, evaluate on a held-out
    window, then recursively forecast `n_months` beyond the available data."""

    monthly_full = _build_monthly_features(segment_df)
    monthly = monthly_full.dropna()

    if len(monthly) < 6:
        return None

    X = monthly[FEATURE_COLS]
    y = monthly["Sales"]

    n_test = 3 if len(monthly) > 6 else 1
    X_train, X_test = X.iloc[:-n_test], X.iloc[-n_test:]
    y_train, y_test = y.iloc[:-n_test], y.iloc[-n_test:]

    model_params = dict(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42)

    eval_model = XGBRegressor(**model_params)
    eval_model.fit(X_train, y_train)
    test_pred = eval_model.predict(X_test)

    mae = mean_absolute_error(y_test, test_pred)
    rmse = np.sqrt(mean_squared_error(y_test, test_pred))

    # Refit on all available history for genuine forward-looking forecasts
    final_model = XGBRegressor(**model_params)
    final_model.fit(X, y)

    history = monthly["Sales"].copy()
    working = history.copy()
    future_dates, future_preds = [], []

    for _ in range(n_months):
        next_date = working.index[-1] + pd.offsets.MonthEnd(1)
        lag1, lag2, lag3 = working.iloc[-1], working.iloc[-2], working.iloc[-3]
        roll3 = working.iloc[-3:].mean()
        month = next_date.month
        quarter = next_date.quarter
        season = (month % 12 + 3) // 3

        X_future = pd.DataFrame(
            [[lag1, lag2, lag3, roll3, month, quarter, season]], columns=FEATURE_COLS
        )
        pred = float(final_model.predict(X_future)[0])

        future_dates.append(next_date)
        future_preds.append(pred)
        working.loc[next_date] = pred

    return {
        "history": history,
        "test_index": y_test.index,
        "test_actual": y_test,
        "test_pred": test_pred,
        "mae": mae,
        "rmse": rmse,
        "future_dates": future_dates,
        "future_preds": future_preds,
    }


def get_segment_df(sales, segment_name):
    if segment_name in ["Furniture", "Technology", "Office Supplies"]:
        return sales[sales["Category"] == segment_name]
    elif segment_name in ["West", "East"]:
        return sales[sales["Region"] == segment_name]
    return sales


# ----------------------------------------------------------------------
# Anomaly detection helpers (Task 4)
# ----------------------------------------------------------------------
@st.cache_data(show_spinner="Detecting anomalies...")
def compute_weekly_anomalies(sales):
    weekly_sales = (
        sales
        .groupby(pd.Grouper(key="Order Date", freq="W"))["Sales"]
        .sum()
        .to_frame()
    )

    iso = IsolationForest(contamination=0.05, random_state=42)
    weekly_sales["Isolation"] = iso.fit_predict(weekly_sales[["Sales"]])
    weekly_sales["Isolation"] = weekly_sales["Isolation"] == -1

    rolling_mean = weekly_sales["Sales"].rolling(8).mean()
    rolling_std = weekly_sales["Sales"].rolling(8).std()
    weekly_sales["ZScore"] = (weekly_sales["Sales"] - rolling_mean) / rolling_std
    weekly_sales["Z_Anomaly"] = weekly_sales["ZScore"].abs() > 2
    weekly_sales["Z_Anomaly"] = weekly_sales["Z_Anomaly"].fillna(False)

    weekly_sales["Detected by Both"] = weekly_sales["Isolation"] & weekly_sales["Z_Anomaly"]

    return weekly_sales


# ----------------------------------------------------------------------
# Demand segmentation helpers (Task 5: KMeans + PCA)
# ----------------------------------------------------------------------
CLUSTER_NAMES = {
    0: "Low Volume, Stable Demand",
    1: "High Volume, Stable Demand",
    2: "Premium / High Value Products",
    3: "Growing Demand",
}

STOCKING_STRATEGY = {
    "Low Volume, Stable Demand": "Maintain minimum inventory and replenish based on demand.",
    "High Volume, Stable Demand": "Maintain high stock levels and prioritize continuous availability.",
    "Premium / High Value Products": "Monitor inventory carefully and avoid stockouts due to high revenue impact.",
    "Growing Demand": "Increase inventory gradually and monitor demand trends to support future growth.",
}


@st.cache_data(show_spinner="Building demand segments...")
def compute_demand_segments(sales):
    monthly_subcategory = (
        sales
        .groupby([pd.Grouper(key="Order Date", freq="ME"), "Sub-Category"])["Sales"]
        .sum()
        .reset_index()
    )

    feature_df = (
        monthly_subcategory
        .groupby("Sub-Category")
        .agg(
            Total_Sales=("Sales", "sum"),
            Sales_Volatility=("Sales", "std"),
            Average_Order_Value=("Sales", "mean"),
        )
    )

    growth = monthly_subcategory.pivot(index="Order Date", columns="Sub-Category", values="Sales")
    growth_rate = (
        (growth.iloc[-12:].mean() - growth.iloc[:12].mean()) / growth.iloc[:12].mean()
    ) * 100
    feature_df["Growth_Rate"] = growth_rate
    feature_df = feature_df.fillna(0)

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(feature_df)

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    feature_df["Cluster"] = kmeans.fit_predict(scaled_features)
    feature_df["Cluster_Name"] = feature_df["Cluster"].map(CLUSTER_NAMES)

    pca = PCA(n_components=2)
    pca_features = pca.fit_transform(scaled_features)
    plot_df = pd.DataFrame({
        "PC1": pca_features[:, 0],
        "PC2": pca_features[:, 1],
        "Cluster": feature_df["Cluster"].values,
        "Cluster_Name": feature_df["Cluster_Name"].values,
        "Sub-Category": feature_df.index,
    })

    return feature_df, plot_df


# ----------------------------------------------------------------------
# Page renderers
# ----------------------------------------------------------------------
def page_sales_overview(sales):
    st.title("📊 Sales Overview")

    regions = sorted(sales["Region"].dropna().unique().tolist())
    categories = sorted(sales["Category"].dropna().unique().tolist())

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        selected_regions = st.multiselect("Region", regions, default=regions)
    with col_f2:
        selected_categories = st.multiselect("Category", categories, default=categories)

    filtered = sales[
        sales["Region"].isin(selected_regions) & sales["Category"].isin(selected_categories)
    ]

    if filtered.empty:
        st.warning("No data for the selected filters.")
        return

    total_sales = filtered["Sales"].sum()
    avg_order = filtered["Sales"].mean()
    n_orders = filtered["Order ID"].nunique() if "Order ID" in filtered.columns else len(filtered)

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Sales", f"${total_sales:,.0f}")
    m2.metric("Average Line-Item Sale", f"${avg_order:,.2f}")
    m3.metric("Orders", f"{n_orders:,}")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Yearly Sales")
        yearly_sales = filtered.groupby("Year")["Sales"].sum().sort_index()
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(x=yearly_sales.index.astype(str), y=yearly_sales.values, palette="viridis", ax=ax)
        ax.set_xlabel("Year")
        ax.set_ylabel("Total Sales")
        ax.set_title("Sales by Year", fontsize=13, weight="bold")
        st.pyplot(fig)

    with col2:
        st.subheader("Sales by Category")
        category_sales = filtered.groupby("Category")["Sales"].sum().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(x=category_sales.index, y=category_sales.values, palette="viridis", ax=ax)
        ax.set_xlabel("Category")
        ax.set_ylabel("Total Sales")
        ax.set_title("Revenue by Product Category", fontsize=13, weight="bold")
        plt.setp(ax.get_xticklabels(), rotation=15)
        st.pyplot(fig)

    st.subheader("Monthly Sales Trend")
    monthly_sales = (
        filtered.groupby(pd.Grouper(key="Order Date", freq="ME"))["Sales"].sum().reset_index()
    )
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(monthly_sales["Order Date"], monthly_sales["Sales"], marker="o", linewidth=2, color="royalblue")
    ax.set_xlabel("Order Date")
    ax.set_ylabel("Monthly Sales")
    ax.set_title("Monthly Sales Trend", fontsize=13, weight="bold")
    ax.grid(True)
    st.pyplot(fig)

    st.subheader("Regional Sales Trend by Year")
    region_year_sales = filtered.groupby(["Year", "Region"])["Sales"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=region_year_sales, x="Year", y="Sales", hue="Region", marker="o", ax=ax)
    ax.set_title("Regional Sales Trend", fontsize=13, weight="bold")
    st.pyplot(fig)


def page_forecast_explorer(sales):
    st.title("🔮 Forecast Explorer")
    st.caption("Forecasts are produced with the notebook's best-performing model: XGBoost.")

    col1, col2 = st.columns(2)
    with col1:
        segment_name = st.selectbox(
            "Segment", ["Furniture", "Technology", "Office Supplies", "West", "East"]
        )
    with col2:
        n_months = st.slider("Months to forecast", min_value=1, max_value=3, value=3)

    segment_df = get_segment_df(sales, segment_name)
    result = train_and_forecast(segment_df, n_months)

    if result is None:
        st.warning("Not enough monthly history for this segment to train a model.")
        return

    m1, m2 = st.columns(2)
    m1.metric("MAE (holdout)", f"{result['mae']:,.2f}")
    m2.metric("RMSE (holdout)", f"{result['rmse']:,.2f}")

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(result["history"].index, result["history"].values, label="Historical Sales", color="royalblue")
    ax.plot(
        result["test_index"], result["test_pred"],
        label="Holdout Prediction", color="darkorange", linewidth=2, marker="o",
    )
    ax.plot(
        result["future_dates"], result["future_preds"],
        label=f"Forecast (next {n_months} month{'s' if n_months > 1 else ''})",
        color="green", linewidth=2, marker="o", linestyle="--",
    )
    ax.set_title(f"XGBoost Forecast — {segment_name}", fontsize=14, weight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    st.subheader("Forecasted Values")
    forecast_table = pd.DataFrame({
        "Month": [d.strftime("%B %Y") for d in result["future_dates"]],
        "Predicted Sales": [round(p, 2) for p in result["future_preds"]],
    })
    st.dataframe(forecast_table, use_container_width=True, hide_index=True)


def page_anomaly_report(sales):
    st.title("🚨 Anomaly Report")

    weekly_sales = compute_weekly_anomalies(sales)

    st.subheader("Isolation Forest — Weekly Sales Anomalies")
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(weekly_sales.index, weekly_sales["Sales"], label="Weekly Sales")
    anomalies = weekly_sales[weekly_sales["Isolation"]]
    ax.scatter(anomalies.index, anomalies["Sales"], color="red", s=80, label="Anomaly")
    ax.set_title("Isolation Forest - Weekly Sales Anomalies", fontsize=13, weight="bold")
    ax.set_xlabel("Week")
    ax.set_ylabel("Sales")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    st.subheader("Z-Score — Weekly Sales Anomalies")
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(weekly_sales.index, weekly_sales["Sales"], label="Weekly Sales")
    z_anomalies = weekly_sales[weekly_sales["Z_Anomaly"]]
    ax.scatter(z_anomalies.index, z_anomalies["Sales"], color="orange", s=80, label="Z-Score Anomaly")
    ax.set_title("Z-Score Based Weekly Sales Anomalies", fontsize=13, weight="bold")
    ax.set_xlabel("Week")
    ax.set_ylabel("Sales")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    st.subheader("Anomaly Table")
    combined = weekly_sales[
        weekly_sales["Isolation"] | weekly_sales["Z_Anomaly"]
    ].copy()
    combined = combined.reset_index().rename(columns={"Order Date": "Week"})
    combined["Sales"] = combined["Sales"].round(2)
    combined["ZScore"] = combined["ZScore"].round(2)
    st.dataframe(
        combined[["Week", "Sales", "ZScore", "Isolation", "Z_Anomaly", "Detected by Both"]],
        use_container_width=True,
        hide_index=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Isolation Forest anomalies", int(weekly_sales["Isolation"].sum()))
    c2.metric("Z-Score anomalies", int(weekly_sales["Z_Anomaly"].sum()))
    c3.metric("Detected by both", int(weekly_sales["Detected by Both"].sum()))


def page_demand_segments(sales):
    st.title("🧩 Demand Segments")

    feature_df, plot_df = compute_demand_segments(sales)

    st.subheader("K-Means Product Demand Segmentation (PCA Projection)")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="Cluster_Name", palette="Set2", s=140, ax=ax)
    for _, row in plot_df.iterrows():
        ax.text(row["PC1"], row["PC2"], row["Sub-Category"], fontsize=8)
    ax.set_title("Demand Segments (PCA Projection)", fontsize=13, weight="bold")
    ax.grid(True)
    st.pyplot(fig)

    st.subheader("Cluster Table")
    display_df = feature_df[
        ["Total_Sales", "Growth_Rate", "Sales_Volatility", "Average_Order_Value", "Cluster_Name"]
    ].sort_values("Cluster_Name").round(2)
    st.dataframe(display_df, use_container_width=True)

    st.subheader("Recommended Stocking Strategy")
    strategy_df = pd.DataFrame({
        "Cluster": list(STOCKING_STRATEGY.keys()),
        "Recommended Strategy": list(STOCKING_STRATEGY.values()),
    })
    st.dataframe(strategy_df, use_container_width=True, hide_index=True)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    st.sidebar.title("Sales Forecasting & Demand Intelligence")
    page = st.sidebar.radio(
        "Navigate",
        ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Demand Segments"],
    )

    sales = load_data()

    if sales is None:
        st.error(
            "Couldn't find `train.csv`. Place it next to app.py (or in a `data/` folder) "
            "and rerun the app."
        )
        st.stop()

    if page == "Sales Overview":
        page_sales_overview(sales)
    elif page == "Forecast Explorer":
        page_forecast_explorer(sales)
    elif page == "Anomaly Report":
        page_anomaly_report(sales)
    elif page == "Demand Segments":
        page_demand_segments(sales)


if __name__ == "__main__":
    main()