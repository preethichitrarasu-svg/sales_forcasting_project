
import streamlit as st
import pandas as pd
import joblib
import os

# Page settings
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide"
)

# Dashboard title
st.title("📊 Sales Forecasting Dashboard")
st.write("Sales Analysis and Future Sales Prediction")

# Check required files
required_files = [
    "output/cleaned_sales.csv",
    "output/daily_sales.csv",
    "output/monthly_sales.csv",
    "models/sales_model.pkl",
    "models/features.pkl"
]

missing_files = [file for file in required_files if not os.path.exists(file)]

if missing_files:
    st.error("Required project files are missing:")
    for file in missing_files:
        st.write(f"- {file}")
    st.info("First run project steps 01 to 05 successfully.")
    st.stop()

# Load datasets
data = pd.read_csv("output/cleaned_sales.csv")
daily = pd.read_csv("output/daily_sales.csv")
monthly = pd.read_csv("output/monthly_sales.csv")

data["Date"] = pd.to_datetime(data["Date"])
daily["Date"] = pd.to_datetime(daily["Date"])
monthly["Month"] = monthly["Month"].astype(str)

# Load trained model
model = joblib.load("models/sales_model.pkl")
features = joblib.load("models/features.pkl")

# Business overview
st.header("📈 Business Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Revenue",
        f"{data['Sales'].sum():,.2f}"
    )

with col2:
    st.metric(
        "Total Orders",
        data["Order_ID"].nunique()
    )

with col3:
    st.metric(
        "Total Quantity",
        int(data["Quantity"].sum())
    )

with col4:
    st.metric(
        "Average Sales",
        f"{data['Sales'].mean():,.2f}"
    )

st.divider()

# Dataset preview
st.header("📋 Sales Dataset")
st.dataframe(data.head(20), use_container_width=True)

# Monthly sales
st.header("📅 Monthly Sales Analysis")
st.line_chart(
    monthly.set_index("Month")["Sales"]
)

# Category-wise sales
st.header("📦 Category-wise Sales")
category_sales = data.groupby("Category")["Sales"].sum()
st.bar_chart(category_sales)

# Region-wise sales
st.header("🌍 Region-wise Sales")
region_sales = data.groupby("Region")["Sales"].sum()
st.bar_chart(region_sales)

# Customer type analysis
st.header("👥 Customer Type Analysis")
customer_sales = data.groupby("Customer_Type")["Sales"].sum()
st.bar_chart(customer_sales)

# Display saved visualizations
st.divider()
st.header("📊 Sales Visualizations")

graph_files = [
    ("Daily Sales", "graphs/daily_sales.png"),
    ("Monthly Sales", "graphs/monthly_sales.png"),
    ("Category Sales", "graphs/category_sales.png"),
    ("Region Sales", "graphs/region_sales.png"),
    ("Sales Trend", "graphs/sales_trend.png")
]

for title, path in graph_files:
    if os.path.exists(path):
        st.subheader(title)
        st.image(path, use_container_width=True)

# Future sales forecasting
st.divider()
st.header("🔮 Next 30 Days Sales Forecast")

if st.button("Generate Forecast"):

    history = daily["Sales"].astype(float).tolist()
    last_date = daily["Date"].max()

    forecast_results = []

    for i in range(1, 31):

        future_date = last_date + pd.Timedelta(days=i)

        row = {
            "Day": future_date.day,
            "Month": future_date.month,
            "Year": future_date.year,
            "DayOfWeek": future_date.dayofweek,
            "Lag_1": history[-1],
            "Lag_7": history[-7],
            "Lag_14": history[-14],
            "Lag_28": history[-28],
            "Rolling_Mean_7": sum(history[-7:]) / 7,
            "Rolling_Mean_28": sum(history[-28:]) / 28
        }

        input_data = pd.DataFrame([row])[features]

        prediction = model.predict(input_data)[0]
        prediction = max(0, prediction)

        forecast_results.append({
            "Date": future_date,
            "Predicted_Sales": round(prediction, 2)
        })

        history.append(prediction)

    forecast = pd.DataFrame(forecast_results)

    # Save forecast
    os.makedirs("output", exist_ok=True)
    forecast.to_csv(
        "output/next_30_days_forecast.csv",
        index=False
    )

    st.success("Forecast generated successfully!")

    # Forecast total
    st.metric(
        "Total Predicted Sales (30 Days)",
        f"{forecast['Predicted_Sales'].sum():,.2f}"
    )

    # Forecast chart
    st.subheader("Future Sales Prediction")
    st.line_chart(
        forecast.set_index("Date")["Predicted_Sales"]
    )

    # Forecast table
    st.subheader("Forecast Details")
    st.dataframe(forecast, use_container_width=True)

    # Download forecast
    csv_data = forecast.to_csv(index=False)

    st.download_button(
        label="⬇️ Download Forecast CSV",
        data=csv_data,
        file_name="sales_forecast.csv",
        mime="text/csv"
    )

st.divider()

st.caption(
    "Sales Forecasting Project | Python | Pandas | "
    "Scikit-learn | Streamlit"
)

st.caption(
    "Forecasts are estimates based on historical sales data."
)
