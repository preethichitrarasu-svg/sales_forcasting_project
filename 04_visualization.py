
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("========== SALES DATA VISUALIZATION ==========")

# Create graphs folder
os.makedirs("graphs", exist_ok=True)

# Set graph style
sns.set_theme(style="whitegrid")

# Load datasets
daily = pd.read_csv("output/daily_sales.csv")
monthly = pd.read_csv("output/monthly_sales.csv")
category = pd.read_csv("output/category_sales.csv")
region = pd.read_csv("output/region_sales.csv")

# Convert date column
daily["Date"] = pd.to_datetime(daily["Date"])

# 1. Daily Sales Graph
plt.figure(figsize=(12, 5))

plt.plot(
    daily["Date"],
    daily["Sales"],
    marker="o"
)

plt.title("Daily Sales")
plt.xlabel("Date")
plt.ylabel("Sales Amount")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("graphs/daily_sales.png", dpi=300)
plt.close()


# 2. Monthly Sales Graph
plt.figure(figsize=(12, 5))

plt.plot(
    monthly["Month"],
    monthly["Sales"],
    marker="o"
)

plt.title("Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Sales Amount")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("graphs/monthly_sales.png", dpi=300)
plt.close()


# 3. Category-wise Sales Graph
plt.figure(figsize=(9, 5))

sns.barplot(
    x="Category",
    y="Sales",
    data=category
)

plt.title("Category-wise Sales")
plt.xlabel("Category")
plt.ylabel("Sales Amount")

plt.tight_layout()
plt.savefig("graphs/category_sales.png", dpi=300)
plt.close()


# 4. Region-wise Sales Graph
plt.figure(figsize=(9, 5))

sns.barplot(
    x="Region",
    y="Sales",
    data=region
)

plt.title("Region-wise Sales")
plt.xlabel("Region")
plt.ylabel("Sales Amount")

plt.tight_layout()
plt.savefig("graphs/region_sales.png", dpi=300)
plt.close()


# 5. Sales Trend Graph
plt.figure(figsize=(12, 5))

plt.plot(
    daily["Date"],
    daily["Sales"].rolling(window=30).mean()
)

plt.title("30-Day Sales Trend")
plt.xlabel("Date")
plt.ylabel("Average Sales")

plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("graphs/sales_trend.png", dpi=300)
plt.close()


print("\nALL GRAPHS CREATED SUCCESSFULLY!")
print("Check the graphs folder.")

print("\n========== VISUALIZATION COMPLETED ==========")
