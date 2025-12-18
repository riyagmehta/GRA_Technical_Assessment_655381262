#!/bin/bash

# Activate virtual environment
source venv/bin/activate

# Run training script
python src/train.py "$1"