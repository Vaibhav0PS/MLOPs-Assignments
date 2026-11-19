import argparse
import math
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().with_name("model.joblib")
DEMO_SAMPLE = [5.1, 3.5, 1.4, 0.2]


def main():
    parser = argparse.ArgumentParser(
        description="Predict an Iris species from sepal length, sepal width, petal length and petal width in cm."
    )
    parser.add_argument("features", nargs="*", type=float)
    features = parser.parse_args().features or DEMO_SAMPLE
    if len(features) != 4 or not all(math.isfinite(value) and value > 0 for value in features):
        parser.error("provide exactly four finite, positive measurements")
    try:
        bundle = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        parser.exit(1, "model.joblib is missing. Run train_model.py or rebuild the Docker image.\n")
    prediction = int(bundle["model"].predict([features])[0])
    print("Input:", ", ".join(map(str, features)))
    print("Prediction:", bundle["species"][prediction])


if __name__ == "__main__":
    main()
