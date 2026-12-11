
import pandas as pd
import os

print("========== SALES DATA CLEANING ==========")

# Load original dataset
data = pd.read_csv("dataset/sales_data.csv")

# Create output folder
os.makedirs("output", exist_ok=True)

# Display before cleaning
print("\nBEFORE CLEANING")
print("Total Records:", len(data))

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDuplicate Records:")
print(data.duplicated().sum())

# Remove duplicate records
data = data.drop_duplicates()

# Convert Date into datetime format
data["Date"] = pd.to_datetime(
    data["Date"],
    dayfirst=True,
    errors="coerce"
)

# Convert numeric columns
data["Quantity"] = pd.to_numeric(
    data["Quantity"],
    errors="coerce"
)

data["Unit_Price"] = pd.to_numeric(
    data["Unit_Price"],
    errors="coerce"
)

# Create Sales column
data["Sales"] = data["Quantity"] * data["Unit_Price"]

# Remove invalid and missing values
data = data.dropna(
    subset=["Date", "Quantity", "Unit_Price", "Sales"]
)

# Remove invalid negative values
data = data[
    (data["Quantity"] > 0) &
    (data["Unit_Price"] >= 0)
]

# Sort data by date
data = data.sort_values("Date")

# Save cleaned dataset
data.to_csv("output/cleaned_sales.csv", index=False)

# Display after cleaning
print("\nAFTER CLEANING")
print("Total Records:", len(data))

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDuplicate Records:")
print(data.duplicated().sum())

print("\nUpdated Columns:")
print(data.columns.tolist())

print("\nFirst Five Cleaned Records:")
print(data.head())

print("\nCleaned dataset saved successfully!")
print("Location: output/cleaned_sales.csv")

print("\n========== DATA CLEANING COMPLETED ==========")

