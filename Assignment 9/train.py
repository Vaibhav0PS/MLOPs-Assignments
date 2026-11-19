import argparse
import io
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)


def model_fn(model_dir):
    return joblib.load(Path(model_dir) / "model.joblib")


def input_fn(body, content_type):
    if content_type != "text/csv":
        raise ValueError("Expected text/csv.")
    text = body.decode("utf-8") if isinstance(body, bytes) else body
    rows = np.loadtxt(io.StringIO(text), delimiter=",", ndmin=2)
    if rows.shape[1] != 30 or not np.isfinite(rows).all():
        raise ValueError("Expected 30 finite values per row.")
    return rows


def predict_fn(data, model):
    return model.predict(pd.DataFrame(np.asarray(data), columns=model.feature_names_in_))


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--train", type=Path, default=os.getenv("SM_CHANNEL_TRAIN"))
    parser.add_argument("--test", type=Path, default=os.getenv("SM_CHANNEL_TEST"))
    parser.add_argument("--model-dir", type=Path, default=os.getenv("SM_MODEL_DIR"))
    args = parser.parse_args()
    if any(path is None for path in (args.train, args.test, args.model_dir)):
        parser.error("Set the SageMaker channels and model directory or supply them as arguments.")

    train_set = pd.read_csv(args.train / "train.csv")
    test_set = pd.read_csv(args.test / "test.csv")
    feature_names = train_set.columns.drop("target")
    model = RandomForestClassifier(
        n_estimators=args.n_estimators, max_depth=args.max_depth, random_state=42,
    )
    model.fit(train_set[feature_names], train_set["target"])
    actual = test_set["target"]
    predicted = model.predict(test_set[feature_names])
    probability_benign = model.predict_proba(test_set[feature_names])[:, 1]
    metrics = {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "auc": roc_auc_score(actual, probability_benign),
        "malignant_recall": recall_score(actual, predicted, pos_label=0, zero_division=0),
    }
    matrix = confusion_matrix(actual, predicted, labels=[0, 1]).tolist()
    for metric, value in metrics.items():
        print(f"test_{metric}={value:.6f}", flush=True)
    print(f"confusion_matrix_labels_0_1={matrix}", flush=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_dir / "model.joblib")
    (args.model_dir / "evaluation.json").write_text(
        json.dumps({"metrics": metrics, "confusion_matrix": matrix}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    train()
