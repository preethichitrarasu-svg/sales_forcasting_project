
import pandas as pd
import joblib
import os

print("========== FUTURE SALES PREDICTION ==========")

# 1. Load daily sales data
data = pd.read_csv("output/daily_sales.csv")
data["Date"] = pd.to_datetime(data["Date"])
data = data.sort_values("Date")

# 2. Load trained model and features
model = joblib.load("models/sales_model.pkl")
features = joblib.load("models/features.pkl")

# 3. Get historical sales
history = data["Sales"].astype(float).tolist()
last_date = data["Date"].max()

# 4. Generate next 30 days prediction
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

    # Add prediction for next day's calculation
    history.append(prediction)

# 5. Create forecast DataFrame
forecast = pd.DataFrame(forecast_results)

# 6. Save prediction results
os.makedirs("output", exist_ok=True)

forecast.to_csv(
    "output/next_30_days_forecast.csv",
    index=False
)

# 7. Display predictions
print("\nNEXT 30 DAYS SALES FORECAST")
print(forecast.to_string(index=False))

print("\nTotal Predicted Sales:",
      round(forecast["Predicted_Sales"].sum(), 2))

print("\nForecast saved successfully!")
print("File: output/next_30_days_forecast.csv")

print("\n========== PREDICTION COMPLETED ==========")
