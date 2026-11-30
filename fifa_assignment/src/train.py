import os
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from utils import evaluate_model

# ------------------------------------
# MLflow Tracking & Experiment Setup
# ------------------------------------
# Set SQLite backend tracking URI for Model Registry support
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("FIFA Player Position Classification")

# ------------------------------------
# Load Dataset
# ------------------------------------
data_path = os.path.join("data", "processed_players.csv")
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Processed data file not found at {data_path}. Please run src/preprocess.py first.")

df = pd.read_csv(data_path)

X = df.drop("target", axis=1)
y = df["target"]

# ------------------------------------
# Train Test Split (80% Train, 20% Test)
# ------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# ------------------------------------
# Feature Scaling
# ------------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ------------------------------------
# Define Models
# ------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

best_model_name = None
best_f1_score = -1.0
best_run_id = None
summary_results = []

# ------------------------------------
# Train + Log Every Model
# ------------------------------------
for model_name, model in models.items():

    with mlflow.start_run(run_name=model_name) as run:

        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        results = evaluate_model(
            model,
            X_test,
            y_test,
            model_name,
        )

        # Log parameters
        mlflow.log_param("model_name", model_name)
        params = model.get_params()
        for key, val in params.items():
            if isinstance(val, (int, float, str, bool)):
                mlflow.log_param(key, val)

        # Log metrics
        mlflow.log_metric("accuracy", results["accuracy"])
        mlflow.log_metric("precision", results["precision"])
        mlflow.log_metric("recall", results["recall"])
        mlflow.log_metric("f1_score", results["f1"])

        # Log visual and report artifacts
        mlflow.log_artifact(results["report_path"])
        mlflow.log_artifact(results["confusion_matrix_path"])

        # Log trained model artifact
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
        )

        run_id = run.info.run_id
        f1 = results["f1"]
        accuracy = results["accuracy"]

        summary_results.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": results["precision"],
            "Recall": results["recall"],
            "F1 Score": f1,
            "Run ID": run_id,
        })

        print(f"{model_name} logged successfully! (Run ID: {run_id}, F1 Score: {f1:.4f})")

        # Track best performing model based on F1 Score
        if f1 > best_f1_score:
            best_f1_score = f1
            best_model_name = model_name
            best_run_id = run_id

# ------------------------------------
# Model Comparison & Registration
# ------------------------------------
print("\n" + "=" * 55)
print(" EXPERIMENT COMPARISON SUMMARY ")
print("=" * 55)
summary_df = pd.DataFrame(summary_results)
print(summary_df.to_string(index=False))
print("=" * 55)

print(f"\n[BEST MODEL] Best Model Identified: '{best_model_name}' (F1 Score: {best_f1_score:.4f})")
print("Registering best model in MLflow Model Registry...")

model_uri = f"runs:/{best_run_id}/model"
registered_model = mlflow.register_model(
    model_uri=model_uri,
    name="FIFA_Position_Classifier_Best",
)

print(f"[SUCCESS] Successfully registered '{best_model_name}' as 'FIFA_Position_Classifier_Best' (Version {registered_model.version})!")
