import sys
import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, accuracy_score, 
    precision_score, recall_score, f1_score
)

from data_loader import load_admissions, load_vitals, merge_admissions_vitals
from feature_engineering import prepare_features, split_and_scale


def train_models(data_dir: str):
    """
    Train Model A (Logistic Regression) and Model B (Random Forest).
    Save models and scaler to models/ directory.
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
    X, y, _ = prepare_features(merged_df)
    print(f"Features shape: {X.shape}")
    print(f"Target distribution: {sum(y)} readmitted / {len(y)} total")
    
    # Split and scale
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)
    
    # Create models directory
    os.makedirs("models", exist_ok=True)
    
    # Save scaler
    joblib.dump(scaler, "models/scaler.pkl")
    print("\n✓ Scaler saved to models/scaler.pkl")
    
    print("\n" + "=" * 60)
    print("TRAINING MODEL A: LOGISTIC REGRESSION")
    print("=" * 60)
    
    model_a = LogisticRegression(
        random_state=42,
        max_iter=1000,
        class_weight='balanced'
    )
    model_a.fit(X_train, y_train)
    
    # Evaluate Model A
    y_pred_a = model_a.predict(X_test)
    y_proba_a = model_a.predict_proba(X_test)[:, 1]
    
    print("\nModel A Performance:")
    print(f"  Accuracy:  {accuracy_score(y_test, y_pred_a):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred_a, zero_division=0):.4f}")
    print(f"  Recall:    {recall_score(y_test, y_pred_a, zero_division=0):.4f}")
    print(f"  F1-Score:  {f1_score(y_test, y_pred_a, zero_division=0):.4f}")
    print(f"  ROC-AUC:   {roc_auc_score(y_test, y_proba_a):.4f}")
    
    # Save Model A
    joblib.dump(model_a, "models/model_a.pkl")
    print("\n✓ Model A saved to models/model_a.pkl")
    
    print("\n" + "=" * 60)
    print("TRAINING MODEL B: RANDOM FOREST")
    print("=" * 60)
    
    model_b = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=10,
        class_weight='balanced'
    )
    model_b.fit(X_train, y_train)
    
    # Evaluate Model B
    y_pred_b = model_b.predict(X_test)
    y_proba_b = model_b.predict_proba(X_test)[:, 1]
    
    print("\nModel B Performance:")
    print(f"  Accuracy:  {accuracy_score(y_test, y_pred_b):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred_b, zero_division=0):.4f}")
    print(f"  Recall:    {recall_score(y_test, y_pred_b, zero_division=0):.4f}")
    print(f"  F1-Score:  {f1_score(y_test, y_pred_b, zero_division=0):.4f}")
    print(f"  ROC-AUC:   {roc_auc_score(y_test, y_proba_b):.4f}")
    
    # Save Model B
    joblib.dump(model_b, "models/model_b.pkl")
    print("\n✓ Model B saved to models/model_b.pkl")
    
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    auc_a = roc_auc_score(y_test, y_proba_a)
    auc_b = roc_auc_score(y_test, y_proba_b)
    
    print(f"Model A ROC-AUC: {auc_a:.4f}")
    print(f"Model B ROC-AUC: {auc_b:.4f}")
    
    if auc_b > auc_a:
        print(f"\n→ Model B outperforms Model A by {auc_b - auc_a:.4f}")
    else:
        print(f"\n→ Model A outperforms Model B by {auc_a - auc_b:.4f}")
    
    print("\n✓ Training complete!")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/train.py <data_dir>")
        sys.exit(1)
    
    data_dir = sys.argv[1]
    train_models(data_dir)