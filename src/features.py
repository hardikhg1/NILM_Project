"""
features.py
-----------
Step 2 of the NILM pipeline:
  Build rolling and lag features from the total power signal.

Simple English:
  Instead of just looking at this minute's total power,
  we also give the model a 'memory':
    - What was the average power for the last 10 minutes?
    - Was it changing fast?
    - What time of day is it?
  These patterns help the model recognise each appliance.

Feature list (PDF Section 6.2 + extra lags):
  total      - current aggregate power (W)
  roll_mean  - mean of last 10 min  (separates steady vs cycling loads)
  roll_std   - std  of last 10 min  (high when something switches ON/OFF)
  diff       - change from previous minute  (catches switch-on events)
  lag_1      - power 1 min ago
  lag_5      - power 5 min ago
  lag_10     - power 10 min ago
  hour       - hour of day  (kettle in morning, microwave at lunch)
  dow        - day of week  (washer more likely on weekdays)
  minute     - minute within the hour
"""

import pandas as pd
import numpy as np
from pathlib import Path

ROOT          = Path(__file__).parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"


def make_features(df: pd.DataFrame, win: int = 10) -> pd.DataFrame:
    """
    Build feature matrix X from the 'total' power column.

    Args:
        df  : DataFrame with at least a 'total' column and DatetimeIndex
        win : Rolling window size in minutes (default 10)

    Returns:
        DataFrame of features.  Rows that are NaN due to the rolling
        window or lags are dropped — so len(X) < len(df) by `win` rows.
    """
    X = pd.DataFrame(index=df.index)

    # ── Current reading ────────────────────────────────────────────────────
    X["total"]     = df["total"]

    # ── Rolling statistics over last `win` minutes ─────────────────────────
    X["roll_mean"] = df["total"].rolling(win).mean()
    X["roll_std"]  = df["total"].rolling(win).std()

    # ── First difference (how much did power jump since last minute?) ───────
    X["diff"]      = df["total"].diff()

    # ── Lag features (model sees recent history) ───────────────────────────
    X["lag_1"]     = df["total"].shift(1)
    X["lag_5"]     = df["total"].shift(5)
    X["lag_10"]    = df["total"].shift(10)

    # ── Time-of-day features (appliances follow daily rhythms) ─────────────
    X["hour"]      = df.index.hour
    X["dow"]       = df.index.dayofweek   # 0 = Monday, 6 = Sunday
    X["minute"]    = df.index.minute

    # Drop rows with NaN introduced by rolling window and lags
    X = X.dropna()

    return X


def get_targets(df: pd.DataFrame, feature_index: pd.Index) -> dict:
    """
    Extract binary ON/OFF label Series for every appliance,
    aligned to the rows that survived the feature-building step.

    Args:
        df            : processed DataFrame (with '<app>_state' columns)
        feature_index : index returned by make_features()

    Returns:
        dict  {appliance_name: pd.Series of 0/1}
    """
    APPLIANCES = ["fridge", "kettle", "microwave", "washing_machine"]
    targets = {}
    for app in APPLIANCES:
        col = f"{app}_state"
        if col in df.columns:
            targets[app] = df[col].loc[feature_index]
    return targets


def build_features_and_targets(split: str = "train") -> tuple:
    """
    Convenience function: load a saved split, build X and y together.

    Args:
        split : 'train' or 'test'

    Returns:
        (X, targets_dict, raw_df)
    """
    path = PROCESSED_DIR / f"{split}.csv"
    df   = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    X        = make_features(df)
    targets  = get_targets(df, X.index)
    return X, targets, df


if __name__ == "__main__":
    print("Building features for TRAIN split ...")
    X_train, y_train, _ = build_features_and_targets("train")
    print(f"Feature matrix : {X_train.shape[0]:,} rows x {X_train.shape[1]} features")
    print(f"Features       : {list(X_train.columns)}")
    print("\nClass balance per appliance (% ON):")
    for app, y in y_train.items():
        print(f"  {app:<20}  {y.mean() * 100:.2f}% ON")
    print("\nSample (first 3 rows):")
    print(X_train.head(3).to_string())

