import numpy as np, pandas as pd

TARGET = "y"
LEAKY = ["duration"]            # only known after the call ends
PDAYS_SENTINELS = (999, -1)     # 999 (bank-additional) / -1 (bank.csv) = never contacted


def load_data(path):
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [c.strip().strip('"') for c in df.columns]
    return df


def add_features(X):
    """Pre-call feature cleanup. Stateless, so it is safe inside a Pipeline."""
    X = X.copy()
    X = X.drop(columns=[c for c in LEAKY + [TARGET] if c in X.columns])
    if "pdays" in X.columns:
        never = X["pdays"].isin(PDAYS_SENTINELS)
        X["previously_contacted"] = (~never).astype(int)
        X["pdays"] = X["pdays"].where(~never, np.nan)
    return X
