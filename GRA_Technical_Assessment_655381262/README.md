# Hospital Readmission Prediction Pipeline

This repository implements a supervised learning pipeline to predict hospital readmissions.

## Setup
```bash
./setup.sh
```

This creates a Python virtual environment and installs dependencies from `requirements.txt`.

## Training
```bash
./train.sh data/
```

Trains two models:
- **Model A:** Logistic Regression
- **Model B:** Random Forest Classifier

Saves trained models to `models/` directory.

## Prediction
```bash
./predict.sh data/ outputs/
```

Generates predictions using trained models:
- `outputs/model_a_predictions.csv`
- `outputs/model_b_predictions.csv`

Each file contains `PatientID` and `PredictedProbability` (probability of readmission).



## Models

### Model A: Logistic Regression
- Linear model with balanced class weights
- Simple, interpretable baseline

### Model B: Random Forest
- Ensemble of 100 decision trees
- Max depth: 10
- Handles non-linear relationships

## Evaluation

Models are evaluated using:
- ROC-AUC (primary metric)
- Accuracy
- Precision
- Recall
- F1-Score

Training output shows performance comparison on hold-out test set (20% split).

## Requirements

- Python 3.9+
- Linux/Unix environment
- No GPU required