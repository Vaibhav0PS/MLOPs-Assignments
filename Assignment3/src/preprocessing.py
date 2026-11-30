import os
import pandas as pd

# Get the directory of preprocessing.py
current_dir = os.path.dirname(os.path.abspath(__file__))

# Build path to dataset
csv_path = os.path.join(current_dir, "..", "data", "Titanic-Dataset.csv")

# Load dataset
df = pd.read_csv(csv_path)

print("Dataset Loaded Successfully!\n")

print("Original Shape:", df.shape)

# -------------------------
# Missing Values
# -------------------------
print("\nMissing Values:")
print(df.isnull().sum())

# -------------------------
# Remove Duplicate Rows
# -------------------------
duplicates = df.duplicated().sum()
print("\nDuplicate Rows:", duplicates)

df = df.drop_duplicates()

print("Shape after removing duplicates:", df.shape)

# -------------------------
# Separate Features and Target
# -------------------------
X = df.drop("Survived", axis=1)
y = df["Survived"]

# -------------------------
# Identify Numerical Columns
# -------------------------
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

# -------------------------
# Identify Categorical Columns
# -------------------------
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

print("\nNumerical Columns:")
print(numerical_cols)

print("\nCategorical Columns:")
print(categorical_cols)