"""Feature engineering from notebooks/analysis_model.ipynb.

Used by both training and the API, so the two can never drift apart.
"""
import pandas as pd

TRANSACTION_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

NUMERIC_INPUTS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the engineered columns added."""
    df = df.copy()
    df["balanceDiffOrig"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
    df["balanceDiffDest"] = df["newbalanceDest"] - df["oldbalanceDest"]
    df["origBalanceError"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    df["destBalanceError"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    df["amountToOrigBalance"] = df["amount"] / (df["oldbalanceOrg"] + 1)
    df["amountToDestBalance"] = df["amount"] / (df["oldbalanceDest"] + 1)
    df["origBalanceZero"] = (df["newbalanceOrig"] == 0).astype(int)
    df["destBalanceZero"] = (df["oldbalanceDest"] == 0).astype(int)
    df["origBalanceSufficient"] = (df["oldbalanceOrg"] >= df["amount"]).astype(int)
    return df
