
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("========== SALES MODEL TRAINING ==========")

# 1. Load daily sales data
data = pd.read_csv("output/daily_sales.csv")
data["Date"] = pd.to_datetime(data["Date"])
data = data.sort_values("Date").reset_index(drop=True)

# 2. Create date features
data["Day"] = data["Date"].dt.day
data["Month"] = data["Date"].dt.month
data["Year"] = data["Date"].dt.year
data["DayOfWeek"] = data["Date"].dt.dayofweek

# 3. Create lag features
for lag in [1, 7, 14, 28]:
    data[f"Lag_{lag}"] = data["Sales"].shift(lag)

# 4. Create rolling average features
data["Rolling_Mean_7"] = data["Sales"].shift(1).rolling(7).mean()
data["Rolling_Mean_28"] = data["Sales"].shift(1).rolling(28).mean()

# 5. Remove missing values
data = data.dropna().reset_index(drop=True)

# 6. Select input and target
features = [
    "Day", "Month", "Year", "DayOfWeek",
    "Lag_1", "Lag_7", "Lag_14", "Lag_28",
    "Rolling_Mean_7", "Rolling_Mean_28"
]

X = data[features]
y = data["Sales"]

# 7. Split data chronologically (80% training, 20% testing)
split_index = int(len(data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 8. Train Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# 9. Predict test data
predictions = model.predict(X_test)

# 10. Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== MODEL PERFORMANCE ==========")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 2))

# 11. Save trained model and feature names
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/sales_model.pkl")
joblib.dump(features, "models/features.pkl")

# 12. Save actual vs predicted results
results = pd.DataFrame({
    "Date": data["Date"].iloc[split_index:].values,
    "Actual_Sales": y_test.values,
    "Predicted_Sales": predictions
})

results.to_csv("output/model_results.csv", index=False)

print("\nModel saved in models folder!")
print("Prediction results saved in output folder!")
print("\n========== MODEL TRAINING COMPLETED ==========")
