import os
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify
import mlflow
import mlflow.sklearn
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# Set MLflow tracking URI to SQLite backend
mlflow.set_tracking_uri("sqlite:///mlflow.db")

MODEL_NAME = "FIFA_Position_Classifier_Best"
POSITION_MAP = {
    0: "Defender",
    1: "Forward",
    2: "Midfielder"
}

# Global objects for model and scaler
model = None
scaler = None

def load_ml_components():
    global model, scaler
    try:
        # Load registered model from MLflow Registry
        model_uri = f"models:/{MODEL_NAME}/latest"
        print(f"[INFO] Loading MLflow registered model from {model_uri}...")
        model = mlflow.sklearn.load_model(model_uri)
        
        # Load training dataset and fit StandardScaler
        data_path = os.path.join("data", "processed_players.csv")
        df_train = pd.read_csv(data_path)
        X_train = df_train.drop("target", axis=1)
        
        scaler = StandardScaler()
        scaler.fit(X_train)
        print("[SUCCESS] Model and Scaler loaded successfully!")
    except Exception as e:
        print(f"[ERROR] Failed to load model or scaler: {e}")

# Load model and scaler on app start
load_ml_components()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy" if model is not None else "degraded",
        "model_registered_name": MODEL_NAME,
        "classes": list(POSITION_MAP.values())
    })

@app.route("/api/predict", methods=["POST"])
def predict():
    if model is None or scaler is None:
        return jsonify({"status": "error", "message": "Model not loaded properly"}), 500
    
    try:
        data = request.json
        
        # Extract features in correct order
        feature_order = [
            "age", "height_cm", "weight_kg", "overall", "potential",
            "pace", "shooting", "passing", "dribbling", "defending",
            "physic", "preferred_foot", "weak_foot", "skill_moves",
            "international_reputation"
        ]
        
        input_values = [float(data.get(feat, 0)) for feat in feature_order]
        
        # Convert to DataFrame and Scale
        input_df = pd.DataFrame([input_values], columns=feature_order)
        input_scaled = scaler.transform(input_df)
        
        # Predict class & probabilities
        pred_class_idx = int(model.predict(input_scaled)[0])
        probabilities = model.predict_proba(input_scaled)[0]
        
        predicted_label = POSITION_MAP.get(pred_class_idx, "Unknown")
        
        prob_dict = {
            POSITION_MAP[i]: round(float(probabilities[i]) * 100, 2)
            for i in range(len(POSITION_MAP))
        }
        
        return jsonify({
            "status": "success",
            "predicted_position": predicted_label,
            "confidence": prob_dict[predicted_label],
            "probabilities": prob_dict
        })
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)

