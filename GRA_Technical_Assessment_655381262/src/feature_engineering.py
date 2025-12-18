import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def prepare_features(df: pd.DataFrame):
    """
    Prepare features for modeling.
    Returns: X (features), y (target), patient_ids
    """
    # Create a copy to avoid modifying original
    data = df.copy()
    
    # Store PatientID for predictions
    patient_ids = data['PatientID'].values
    
    # Encode Gender (Male=1, Female=0)
    data['Gender_Male'] = (data['Gender'] == 'Male').astype(int)
    
    # Calculate length of stay
    data['LengthOfStay'] = (
        data['DischargeDate'] - data['AdmissionDate']
    ).dt.days
    
    # Handle missing vitals (fill with median)
    data['avg_heart_rate'] = data['avg_heart_rate'].fillna(
        data['avg_heart_rate'].median()
    )
    data['avg_systolic_bp'] = data['avg_systolic_bp'].fillna(
        data['avg_systolic_bp'].median()
    )
    
    # Select features
    feature_cols = [
        'Age',
        'Gender_Male',
        'LengthOfStay',
        'avg_heart_rate',
        'avg_systolic_bp'
    ]
    
    X = data[feature_cols].values
    y = data['Readmitted'].values
    
    return X, y, patient_ids


def split_and_scale(X, y):
    """
    Split data into train/test and scale features.
    Returns: X_train, X_test, y_train, y_test, scaler
    """
    # Split 80/20
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler