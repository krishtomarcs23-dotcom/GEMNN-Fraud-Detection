# GEMNN-E: Explainable Ensemble Framework for Fraud Detection

## Overview
GEMNN-E is a generalized explainable ensemble learning framework designed to improve fraud detection under severe class imbalance.

## Features
- Baseline Models (Logistic, RF, XGBoost)
- SMOTE balancing
- Soft-voting ensemble (GEMNN-E)
- Stratified 5-fold cross-validation
- SHAP explainability
- Automated visualization & reporting

## Dataset
Credit Card Fraud Detection Dataset (Kaggle)

Place dataset in:
data/creditcard.csv

## Run Instructions

Install dependencies:
pip install -r requirements.txt

Run:
python src/main.py

## Outputs
- Trained models saved in outputs/models
- Plots saved in outputs/plots
- Performance CSV in outputs/reports

## Research Contribution
This project proposes a unified explainable ensemble framework addressing:
- Class imbalance
- Generalization instability
- Black-box interpretability
