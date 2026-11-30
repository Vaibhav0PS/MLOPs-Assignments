import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.preprocessing import StandardScaler

# Set MLflow tracking URI
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Position mapping
POSITION_MAP = {
    0: "Defender",
    1: "Forward",
    2: "Midfielder"
}

def predict_player_position(player_data):
    """
    Load the registered model from MLflow and predict player position.
    """
    model_name = "FIFA_Position_Classifier_Best"
    model_uri = f"models:/{model_name}/latest"
    
    print(f"Loading registered model '{model_name}' from MLflow...")
    model = mlflow.sklearn.load_model(model_uri)
    
    # Load scaling parameters from training data
    df_train = pd.read_csv("data/processed_players.csv")
    X_train = df_train.drop("target", axis=1)
    
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    # Format input data
    input_df = pd.DataFrame([player_data])
    
    # Match feature order
    input_df = input_df[X_train.columns]
    
    # Scale features
    input_scaled = scaler.transform(input_df)
    
    # Predict position
    pred_class = model.predict(input_scaled)[0]
    pred_probs = model.predict_proba(input_scaled)[0]
    
    predicted_label = POSITION_MAP.get(pred_class, "Unknown")
    
    print("\n" + "=" * 50)
    print(" PLAYER POSITION PREDICTION RESULTS ")
    print("=" * 50)
    print(f"Predicted Position Group : {predicted_label}")
    print("\nClass Probabilities:")
    for cls_idx, label in POSITION_MAP.items():
        print(f"  - {label:<15}: {pred_probs[cls_idx] * 100:.2f}%")
    print("=" * 50)
    
    return predicted_label, pred_probs



if __name__ == "__main__":
    # Sample Test Player (Attacking Forward profile e.g., Fast striker)
    sample_forward = {
        "age": 24,
        "height_cm": 185,
        "weight_kg": 81,
        "overall": 88,
        "potential": 92,
        "pace": 91,
        "shooting": 89,
        "passing": 78,
        "dribbling": 86,
        "defending": 35,
        "physic": 77,
        "preferred_foot": 1,  # 1 = Right, 0 = Left
        "weak_foot": 4,
        "skill_moves": 4,
        "international_reputation": 4
    }
    
    print("Testing Registered Model with Sample Forward Profile:")
    predict_player_position(sample_forward)
