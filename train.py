"""
Train the final churn model (XGBoost pipeline with the best GridSearch params),
evaluate it on a held-out test set, and save:
  - churn_model.pkl   : the pipeline refit on all data (used by the app)
  - model_report.json : test-set metrics, confusion matrix, ROC curve, feature importance

Run:  python train.py
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
FEATURES = CATEGORICAL_COLS + NUMERIC_COLS


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df = df.drop(columns="customerID").drop_duplicates().reset_index(drop=True)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    X = df[FEATURES]
    y = df["Churn"].map({"No": 0, "Yes": 1})
    return X, y


def preprocessor():
    return ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
        ("numerical", StandardScaler(), NUMERIC_COLS),
    ])


def xgb_model():
    # Best params from GridSearchCV (scoring='f1') in the notebook
    return XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.01,
        subsample=0.8, colsample_bytree=0.8, gamma=0.1,
        reg_lambda=1, scale_pos_weight=2.8, random_state=42,
    )


def evaluate(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred),
        "Recall": recall_score(y, pred),
        "F1": f1_score(y, pred),
        "ROC-AUC": roc_auc_score(y, proba),
    }


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    best = Pipeline([("preprocessor", preprocessor()), ("classifier", xgb_model())]).fit(X_train, y_train)
    metrics = {"train": evaluate(best, X_train, y_train), "test": evaluate(best, X_test, y_test)}
    print({k: round(v, 3) for k, v in metrics["test"].items()})

    proba = best.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    idx = np.linspace(0, len(fpr) - 1, 120).astype(int)

    perm = permutation_importance(best, X_test, y_test, scoring="f1",
                                  n_repeats=10, random_state=42, n_jobs=-1)
    importance = dict(sorted(zip(FEATURES, perm.importances_mean.round(4).tolist()),
                             key=lambda kv: kv[1], reverse=True))

    report = {
        "best_model": "XGBoost",
        "metrics": metrics,
        "confusion_matrix": confusion_matrix(y_test, best.predict(X_test)).tolist(),
        "roc": {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()},
        "feature_importance": importance,
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    }
    with open("model_report.json", "w") as f:
        json.dump(report, f, indent=2)

    # Refit the chosen model on all data for deployment
    best.fit(X, y)
    joblib.dump(best, "churn_model.pkl")
    print("Saved churn_model.pkl and model_report.json")
