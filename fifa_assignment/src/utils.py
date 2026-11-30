import os
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def evaluate_model(model, X_test, y_test, model_name):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )
    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )
    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )

    cm = confusion_matrix(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
    )

    os.makedirs("reports", exist_ok=True)
    os.makedirs("confusion_matrices", exist_ok=True)

    report_path = f"reports/{model_name}_report.txt"

    with open(report_path, "w") as file:
        file.write(report)

    plt.figure(figsize=(6,5))
    plt.imshow(cm)

    plt.title(model_name)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for i in range(len(cm)):
        for j in range(len(cm)):
            plt.text(
                j,
                i,
                cm[i][j],
                ha="center",
                va="center",
            )

    image_path = f"confusion_matrices/{model_name}.png"

    plt.savefig(image_path)
    plt.close()

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "report_path": report_path,
        "confusion_matrix_path": image_path,
    }