import os
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif

# -----------------------------
# Load Dataset
# -----------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_dir, "..", "data", "Titanic-Dataset.csv")

df = pd.read_csv(csv_path)

# Drop unnecessary columns
df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])

X = df.drop("Survived", axis=1)
y = df["Survived"]

# Numerical and Categorical columns
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = X.select_dtypes(include=["object"]).columns

# -----------------------------
# Numerical Pipeline
# -----------------------------
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# -----------------------------
# Categorical Pipeline
# -----------------------------
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# -----------------------------
# Combine
# -----------------------------
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

# Transform data
X_processed = preprocessor.fit_transform(X)

# -----------------------------
# Feature Selection
# -----------------------------
selector = SelectKBest(score_func=f_classif, k=5)

X_selected = selector.fit_transform(X_processed, y)

print("Feature Selection Completed!")

print("\nShape before selection:", X_processed.shape)
print("Shape after selection :", X_selected.shape)