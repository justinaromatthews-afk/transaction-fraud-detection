"""Train the model with the same steps and settings as the notebook.

Usage:  python train.py [path/to/AIML Dataset.csv]
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, classification_report,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from backend.features import add_features
from backend.predictor import MODEL_PATH

RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = next(
    (path for path in (
        PROJECT_ROOT / "data" / "AIML Dataset.csv",
        PROJECT_ROOT / "data" / "raw" / "AIML Dataset.csv",
    ) if path.exists()),
    PROJECT_ROOT / "data" / "AIML Dataset.csv",
)


def main(data_path: Path, model_path: Path = MODEL_PATH):
    if not data_path.exists():
        sys.exit(f"Dataset not found: {data_path}")

    print("Loading data...")
    df = pd.read_csv(data_path).dropna(subset=["isFraud"])
    df = add_features(df).drop(columns=["nameOrig", "nameDest", "isFlaggedFraud"], errors="ignore")
    X, y = df.drop(columns=["isFraud"]), df["isFraud"].astype(int)

    # 70% train, 15% validation, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE)

    categorical = ["type"]
    numerical = [c for c in X.columns if c not in categorical]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numerical),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    X_train_p = preprocessor.fit_transform(X_train)
    X_valid_p = preprocessor.transform(X_valid)
    X_test_p = preprocessor.transform(X_test)

    model = XGBClassifier(
        n_estimators=1500, max_depth=8, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        min_child_weight=5, gamma=0.1, reg_alpha=0.1, reg_lambda=5,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        objective="binary:logistic", eval_metric="aucpr",
        tree_method="hist", early_stopping_rounds=50,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    print("Training...")
    model.fit(X_train_p, y_train, eval_set=[(X_valid_p, y_valid)], verbose=100)

    # Threshold with the best F1 on the validation set
    precision, recall, thresholds = precision_recall_curve(
        y_valid, model.predict_proba(X_valid_p)[:, 1])
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)
    threshold = float(thresholds[np.argmax(f1)])

    prob = model.predict_proba(X_test_p)[:, 1]
    print(f"\nThreshold: {threshold:.6f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, prob):.4f}")
    print(f"PR-AUC:    {average_precision_score(y_test, prob):.4f}")
    print(classification_report(y_test, (prob >= threshold).astype(int),
                                target_names=["Legitimate", "Fraud"], zero_division=0))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"preprocessor": preprocessor, "model": model,
                 "threshold": threshold, "features": X.columns.tolist()}, model_path)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA)
