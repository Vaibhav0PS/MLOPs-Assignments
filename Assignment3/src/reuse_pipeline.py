import os
import joblib
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))

pipeline_path = os.path.join(
    current_dir,
    "..",
    "models",
    "feature_pipeline.pkl"
)

pipeline = joblib.load(pipeline_path)

# Sample new passenger
sample = pd.DataFrame({
    "Pclass": [3],
    "Sex": ["male"],
    "Age": [25],
    "SibSp": [0],
    "Parch": [0],
    "Fare": [7.25],
    "Embarked": ["S"]
})

transformed = pipeline.transform(sample)

print("New Data Transformed Successfully!")
print("Shape:", transformed.shape)
print(transformed)