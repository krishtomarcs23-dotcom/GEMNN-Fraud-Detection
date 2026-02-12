import os
import joblib
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    f1_score,
    confusion_matrix,
    roc_curve
)
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from imblearn.over_sampling import SMOTE


# ---------------------------
# Create Output Directories
# ---------------------------
os.makedirs("../outputs/models", exist_ok=True)
os.makedirs("../outputs/plots", exist_ok=True)
os.makedirs("../outputs/reports", exist_ok=True)


# ---------------------------
# Load Dataset
# ---------------------------
def load_data():
    return pd.read_csv("../data/creditcard.csv")


# ---------------------------
# Preprocessing
# ---------------------------
def preprocess_data(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


# ---------------------------
# Utility Functions
# ---------------------------
def save_model(model, filename):
    joblib.dump(model, f"../outputs/models/{filename}")
    print(f"Saved model: {filename}")


def plot_confusion(y_true, y_pred, name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"../outputs/plots/confusion_{name}.png")
    plt.close()


def plot_roc(y_true, y_proba, name):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label="Model")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"../outputs/plots/roc_{name}.png")
    plt.close()


# ---------------------------
# Train Models
# ---------------------------
def train_models(X_train, X_test, y_train, y_test, use_smote=False):

    if use_smote:
        sm = SMOTE(random_state=42)
        X_train, y_train = sm.fit_resample(X_train, y_train)
        label = "SMOTE"
    else:
        label = "Baseline"

    models = {
        "Logistic": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss")
    }

    results = []

    for name, model in models.items():

        print(f"\n===== {label} - {name} =====")

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        roc = roc_auc_score(y_test, y_proba)
        f1 = f1_score(y_test, y_pred)

        print(classification_report(y_test, y_pred))
        print("ROC-AUC:", roc)

        save_model(model, f"{name}_{label}.pkl")
        plot_confusion(y_test, y_pred, f"{name}_{label}")
        plot_roc(y_test, y_proba, f"{name}_{label}")

        results.append([name, label, roc, f1])

    return results


# ---------------------------
# Cross Validation
# ---------------------------
def cross_validation(df, use_smote=False):

    X = df.drop("Class", axis=1).values
    y = df["Class"]

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss")

    roc_scores = []
    f1_scores = []

    for train_idx, test_idx in skf.split(X, y):

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        if use_smote:
            sm = SMOTE(random_state=42)
            X_train, y_train = sm.fit_resample(X_train, y_train)

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        roc_scores.append(roc_auc_score(y_test, y_proba))
        f1_scores.append(f1_score(y_test, y_pred))

    print("\n===== CROSS VALIDATION =====")
    print("SMOTE:", use_smote)
    print("ROC Mean:", round(np.mean(roc_scores), 4))
    print("ROC Std :", round(np.std(roc_scores), 4))
    print("F1 Mean :", round(np.mean(f1_scores), 4))
    print("F1 Std  :", round(np.std(f1_scores), 4))


# ---------------------------
# SHAP Explainability
# ---------------------------
def shap_explainability(df):

    print("\n===== SHAP ANALYSIS =====")

    X = df.drop("Class", axis=1)
    y = df["Class"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss")
    model.fit(X_scaled, y)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_scaled)

    shap.summary_plot(shap_values, X, show=False)
    plt.title("SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig("../outputs/plots/shap_summary.png")
    plt.close()

    print("Saved SHAP plot.")


# ---------------------------
# Save Results Table
# ---------------------------
def save_results(results):
    df_results = pd.DataFrame(results, columns=["Model", "Type", "ROC-AUC", "F1"])
    df_results.to_csv("../outputs/reports/model_comparison.csv", index=False)
    print("Saved results CSV.")


# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":

    df = load_data()

    print("Dataset Shape:", df.shape)

    X_train, X_test, y_train, y_test = preprocess_data(df)

    baseline_results = train_models(X_train, X_test, y_train, y_test, use_smote=False)
    smote_results = train_models(X_train, X_test, y_train, y_test, use_smote=True)

    all_results = baseline_results + smote_results
    save_results(all_results)

    cross_validation(df, use_smote=False)
    cross_validation(df, use_smote=True)

    shap_explainability(df)
