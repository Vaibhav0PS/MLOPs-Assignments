from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

MODEL_PATH = Path(__file__).resolve().with_name("model.joblib")


def main():
    iris = load_iris()
    train_x, test_x, train_y, test_y = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(train_x, train_y)
    predicted = model.predict(test_x)
    print(f"Training samples: {len(train_x)} | Test samples: {len(test_x)}")
    print(f"Accuracy: {accuracy_score(test_y, predicted):.4f}")
    print(classification_report(test_y, predicted, target_names=iris.target_names,
                                digits=4, zero_division=0))
    joblib.dump({"model": model, "species": iris.target_names.tolist()}, MODEL_PATH)
    print(f"Model saved at: {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
