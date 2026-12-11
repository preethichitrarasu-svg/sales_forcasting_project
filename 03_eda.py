
import pandas as pd
import os

print("========== SALES EXPLORATORY DATA ANALYSIS ==========")

# Load cleaned dataset
data = pd.read_csv("output/cleaned_sales.csv")

# Convert date column
data["Date"] = pd.to_datetime(data["Date"])

os.makedirs("output", exist_ok=True)

# 1. Business Summary
print("\n1. BUSINESS SUMMARY")

print("Total Revenue:", round(data["Sales"].sum(), 2))
print("Total Orders:", data["Order_ID"].nunique())
print("Total Quantity Sold:", data["Quantity"].sum())
print("Average Sales:", round(data["Sales"].mean(), 2))

# 2. Category-wise Sales
print("\n2. CATEGORY-WISE SALES")

category_sales = data.groupby("Category")["Sales"].sum()
print(category_sales)

# 3. Region-wise Sales
print("\n3. REGION-WISE SALES")

region_sales = data.groupby("Region")["Sales"].sum()
print(region_sales)

# 4. Product-wise Sales
print("\n4. PRODUCT-WISE SALES")

product_sales = data.groupby("product")["Sales"].sum()

print("\nTOP 10 PRODUCTS")
print(product_sales.sort_values(ascending=False).head(10))

# 5. Customer Type Analysis
print("\n5. CUSTOMER TYPE ANALYSIS")

customer_sales = data.groupby("Customer_Type")["Sales"].sum()
print(customer_sales)

# 6. Daily Sales
print("\n6. DAILY SALES")

daily_sales = data.groupby(
    data["Date"].dt.normalize()
)["Sales"].sum().reset_index()

daily_sales.columns = ["Date", "Sales"]

# Fill missing dates with zero sales
all_dates = pd.date_range(
    daily_sales["Date"].min(),
    daily_sales["Date"].max(),
    freq="D"
)

daily_sales = (
    daily_sales.set_index("Date")
    .reindex(all_dates, fill_value=0)
    .rename_axis("Date")
    .reset_index()
)

# 7. Monthly Sales
print("\n7. MONTHLY SALES")

monthly_sales = daily_sales.copy()

monthly_sales["Month"] = (
    monthly_sales["Date"].dt.to_period("M").astype(str)
)

monthly_sales = monthly_sales.groupby(
    "Month"
)["Sales"].sum().reset_index()

print(monthly_sales)

# Save analysis files
category_sales.to_csv("output/category_sales.csv")
region_sales.to_csv("output/region_sales.csv")
customer_sales.to_csv("output/customer_sales.csv")

daily_sales.to_csv(
    "output/daily_sales.csv",
    index=False
)

monthly_sales.to_csv(
    "output/monthly_sales.csv",
    index=False
)

print("\nEDA FILES SAVED SUCCESSFULLY!")

print("\n========== EDA COMPLETED ==========")
