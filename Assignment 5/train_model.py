from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "iris_model.joblib"


def main():
    iris = load_iris()
    train_x, test_x, train_y, test_y = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(train_x, train_y)
    accuracy = float(accuracy_score(test_y, model.predict(test_x)))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({
        "model": model, "target_names": iris.target_names.tolist(),
        "feature_names": iris.feature_names, "test_accuracy": accuracy,
        "model_version": "1.0.0",
    }, MODEL_PATH)
    print(f"Model saved at: {MODEL_PATH.relative_to(MODEL_PATH.parents[1])}")
    print(f"Training samples: {len(train_x)} | Test samples: {len(test_x)}")
    print(f"Test accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
