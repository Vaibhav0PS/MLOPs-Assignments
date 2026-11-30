from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from feature_selection import make_selector
from preprocessing import CATEGORICAL, NUMERIC, TARGET, make_preprocessor

ROOT = Path(__file__).resolve().parents[1]
FEATURES = NUMERIC + CATEGORICAL


def main():
    raw = pd.read_csv(ROOT / "data" / "Titanic-Dataset.csv")
    print("Dataset loaded successfully.")
    print(f"Original CSV shape: {raw.shape}")
    print("Numerical features:", ", ".join(NUMERIC))
    print("Categorical features:", ", ".join(CATEGORICAL))

    clean = raw.drop_duplicates(ignore_index=True)
    features = clean[FEATURES]
    labels = clean[TARGET]
    print(f"Exact duplicates removed: {len(raw) - len(clean)}")
    print(f"Missing numeric values before imputation: {features[NUMERIC].isna().sum().sum()}")
    print(f"Missing categorical values before imputation: {features[CATEGORICAL].isna().sum().sum()}")

    train, test = train_test_split(features, test_size=0.2, random_state=42, stratify=labels)
    pipeline = Pipeline([
        ("preprocess", make_preprocessor()),
        ("select", make_selector()),
    ])
    pipeline.fit(train, labels.loc[train.index])
    selected = pipeline.get_feature_names_out()
    encoded = pipeline.named_steps["preprocess"].get_feature_names_out()
    removed = encoded[~pipeline.named_steps["select"].get_support()]
    transformed = pd.DataFrame(pipeline.transform(features), columns=selected)
    if not np.isfinite(transformed.to_numpy()).all():
        raise RuntimeError("Transformed data contains missing or infinite values.")

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    transformed.assign(**{TARGET: labels}).to_csv(output / "transformed_data.csv", index=False)
    model_dir = ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    saved = model_dir / "feature_pipeline.pkl"
    joblib.dump(pipeline, saved)

    # Reuse the fitted pipeline for a new passenger with a missing age.
    sample = pd.DataFrame([{
        "Pclass": 3, "Age": np.nan, "SibSp": 0, "Parch": 0, "Fare": 7.25,
        "Sex": "male", "Embarked": "S",
    }], columns=FEATURES)
    restored = joblib.load(saved)
    reloaded = restored.transform(sample)
    np.testing.assert_allclose(reloaded, pipeline.transform(sample))
    np.testing.assert_allclose(restored.transform(test), pipeline.transform(test))
    if not np.isfinite(reloaded).all():
        raise RuntimeError("New sample contains missing or infinite features.")
    pd.DataFrame(reloaded, columns=selected).to_csv(output / "inference_features.csv", index=False)

    print(f"Cleaned rows: {len(clean)} | Fit rows: {len(train)} | Holdout rows: {len(test)}")
    print(f"Preprocessed features before selection: {len(encoded)}")
    print("Removed by SelectKBest:", ", ".join(removed))
    print("Selected features:", ", ".join(selected))
    print(f"Transformed feature shape: {transformed.shape}")
    print(f"Exported CSV shape including target: {(len(transformed), len(selected) + 1)}")
    print(f"Missing values after preprocessing: {transformed.isna().sum().sum()}")
    print("Pipeline saved: models/feature_pipeline.pkl")
    print(f"Reloaded pipeline output for a new sample: {reloaded.shape}")
    print("Missing age in the new passenger was handled by the fitted pipeline.")
    print("Reload checks passed for the new sample and the holdout rows.")


if __name__ == "__main__":
    main()

