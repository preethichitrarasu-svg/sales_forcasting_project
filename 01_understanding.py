
import pandas as pd
import os

print("SALES DATA UNDERSTANDING")

file_path = "dataset/sales_data.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError("Dataset not found!")

data = pd.read_csv(file_path)

print("\nFIRST FIVE RECORDS")
print(data.head())

print("\nLAST FIVE RECORDS")
print(data.tail())

print("\nDATASET SHAPE")
print(data.shape)

print("\nCOLUMN NAMES")
print(data.columns.tolist())

print("\nDATA TYPES")
print(data.dtypes)

print("\nDATASET INFORMATION")
data.info()

print("\nMISSING VALUES")
print(data.isnull().sum())

print("\nDUPLICATE RECORDS")
print(data.duplicated().sum())

print("\nUNIQUE ORDERS")
print(data["Order_ID"].nunique())

print("\nDATE RANGE")
dates = pd.to_datetime(
    data["Date"],
    dayfirst=True,
    errors="coerce"
)

print("Start Date:", dates.min())
print("End Date:", dates.max())

print("\nDATA UNDERSTANDING COMPLETED")
