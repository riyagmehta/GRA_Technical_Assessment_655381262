import sys
import os
import joblib
import pandas as pd

from data_loader import load_admissions, load_vitals, merge_admissions_vitals
from feature_engineering import prepare_features


def generate_predictions(data_dir: str, output_dir: str):
    """
    Load trained models and generate predictions.
    Save to output_dir/model_a_predictions.csv and model_b_predictions.csv
    """
    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)
    
    # Load and merge data
    admissions_path = os.path.join(data_dir, "admissions.csv")
    vitals_path = os.path.join(data_dir, "vitals.csv")
    
    admissions_df = load_admissions(admissions_path)
    vitals_df = load_vitals(vitals_path)
    merged_df = merge_admissions_vitals(admissions_df, vitals_df)
    
    print(f"Loaded {len(merged_df)} admission records")
    
    # Prepare features
    X, _, patient_ids = prepare_features(merged_df)
    
    print("\n" + "=" * 60)
    print("LOADING MODELS")
    print("=" * 60)
    
    # Load scaler and models
    scaler = joblib.load("models/scaler.pkl")
    model_a = joblib.load("models/model_a.pkl")
    model_b = joblib.load("models/model_b.pkl")
    
    print("✓ Loaded scaler")
    print("✓ Loaded Model A")
    print("✓ Loaded Model B")
    
    # Scale features
    X_scaled = scaler.transform(X)
    
    print("\n" + "=" * 60)
    print("GENERATING PREDICTIONS")
    print("=" * 60)
    
    # Generate predictions
    proba_a = model_a.predict_proba(X_scaled)[:, 1]
    proba_b = model_b.predict_proba(X_scaled)[:, 1]
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save Model A predictions
    pred_a_df = pd.DataFrame({
        'PatientID': patient_ids,
        'PredictedProbability': proba_a
    })
    pred_a_path = os.path.join(output_dir, "model_a_predictions.csv")
    pred_a_df.to_csv(pred_a_path, index=False)
    print(f"✓ Model A predictions saved to {pred_a_path}")
    
    # Save Model B predictions
    pred_b_df = pd.DataFrame({
        'PatientID': patient_ids,
        'PredictedProbability': proba_b
    })
    pred_b_path = os.path.join(output_dir, "model_b_predictions.csv")
    pred_b_df.to_csv(pred_b_path, index=False)
    print(f"✓ Model B predictions saved to {pred_b_path}")
    
    print("\n✓ Prediction complete!")
    print(f"  Total predictions: {len(patient_ids)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python src/predict.py <data_dir> <output_dir>")
        sys.exit(1)
    
    data_dir = sys.argv[1]
    output_dir = sys.argv[2]
    generate_predictions(data_dir, output_dir)