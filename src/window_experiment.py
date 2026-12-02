"""
window_experiment.py
--------------------
Evaluates how rolling window size (win = 5, 10, 20, 30 minutes)
affects Random Forest and XGBoost performance across all appliances.

Addresses PDF Section 7 discussion point:
  "how results change with window size"

Usage:
    python src/window_experiment.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from src.data_prep import APPLIANCES, PROCESSED_DIR, load_typical_watts
from src.evaluate import RESULTS_DIR, evaluate_all
from src.features import make_features
from src.models import train_models

WINDOWS = [5, 10, 20, 30]


def run_window_experiment(windows: list[int] = None) -> pd.DataFrame:
    """Train and evaluate RF and XGBoost across multiple rolling window sizes."""
    if windows is None:
        windows = WINDOWS

    train_df = pd.read_csv(
        PROCESSED_DIR / "train.csv",
        parse_dates=["timestamp"],
        index_col="timestamp",
    )
    test_df = pd.read_csv(
        PROCESSED_DIR / "test.csv",
        parse_dates=["timestamp"],
        index_col="timestamp",
    )
    typical_watts = load_typical_watts(PROCESSED_DIR / "config.json")

    all_rows = []
    for win in windows:
        print(f"\n=== Window size: {win} minutes ===")
        X_train = make_features(train_df, win=win)
        X_test = make_features(test_df, win=win)
        train_aligned = train_df.loc[X_train.index]
        test_aligned = test_df.loc[X_test.index]

        preds_by_app = {}
        for app in APPLIANCES:
            state_col = f"{app}_state"
            if state_col not in train_aligned.columns:
                continue
            y_train = train_aligned[state_col]
            models = train_models(X_train, y_train, app)
            preds_by_app[app] = {
                name: pd.Series(model.predict(X_test), index=X_test.index)
                for name, model in models.items()
            }

        win_df = evaluate_all(preds_by_app, test_aligned, on_watts=typical_watts)
        win_df.insert(0, "window_min", win)
        all_rows.append(win_df)

    combined = pd.concat(all_rows, ignore_index=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "window_size_results.csv"
    combined.to_csv(out_path, index=False)
    print(f"\n[OK] Saved: {out_path}")
    return combined


if __name__ == "__main__":
    df_res = run_window_experiment()
    print("\n=== WINDOW SIZE SENSITIVITY SUMMARY (F1-score) ===")
    pivot = df_res.pivot(index=["appliance", "model"], columns="window_min", values="f1")
    print(pivot.to_string())
