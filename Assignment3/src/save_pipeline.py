import os
import joblib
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

# Numerical & Categorical columns
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = X.select_dtypes(include=["object"]).columns

# Numerical Pipeline
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical Pipeline
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Preprocessor
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

# Complete Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("selector", SelectKBest(score_func=f_classif, k=5))
])

# Fit Pipeline
pipeline.fit(X, y)

# Save Pipeline
models_dir = os.path.join(current_dir, "..", "models")
os.makedirs(models_dir, exist_ok=True)

pipeline_path = os.path.join(models_dir, "feature_pipeline.pkl")

joblib.dump(pipeline, pipeline_path)

print("Pipeline Saved Successfully!")
print("Saved at:", pipeline_path)


# Transform entire dataset
X_transformed = pipeline.transform(X)

# Convert to DataFrame
processed_df = pd.DataFrame(X_transformed)

# Save CSV
output_dir = os.path.join(current_dir, "..", "output")
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(output_dir, "transformed_data.csv")

processed_df.to_csv(output_path, index=False)

print("Transformed Dataset Saved Successfully!")