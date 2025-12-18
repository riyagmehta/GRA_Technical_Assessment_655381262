#!/bin/bash

# Activate virtual environment
source venv/bin/activate

# Run prediction script from repo root
cd "$(dirname "$0")"
python src/predict.py "$1" "$2"