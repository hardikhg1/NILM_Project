"""
evaluate.py
-----------
Step 4 of the NILM pipeline — compute evaluation metrics.

Metrics (PDF Section 6.6):

  F1-score
    Why not accuracy?
      A kettle is ON only ~1% of the time.  A model that always says
      "OFF" scores 99% accuracy but is completely useless.
      F1 balances precision (of predicted ONs, how many were real?)
      and recall (of all real ONs, how many did we find?).

  MAE  (Mean Absolute Error, watts)
      predicted_power = predicted_state x typical_ON_wattage
      MAE = mean |predicted_power - actual_power|

  Energy Error  (%)
      | predicted_kWh - actual_kWh | / actual_kWh  x  100
      1-minute samples -> kWh = watts * (1/60) / 1000
"""

import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.metrics import f1_score, mean_absolute_error

try:
    from src.data_prep import TYPICAL_WATTS
except ImportError:
    from data_prep import TYPICAL_WATTS

ROOT        = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results"


# ── Per-appliance, per-model metric computation ────────────────────────────

def evaluate_appliance(
    y_true_state:  pd.Series,
    y_pred_state:  pd.Series,
    true_watts:    pd.Series,
    appliance:     str,
    on_watts:      dict = None,
) -> dict:
    """
    Compute F1, MAE and energy error for one (appliance, model) pair.

    Args:
        y_true_state : actual ON/OFF labels  (0 or 1)
        y_pred_state : predicted ON/OFF labels (0 or 1)
        true_watts   : actual power readings in watts
        appliance    : name used to look up typical ON wattage
        on_watts     : optional {appliance: watts} dict (defaults to TYPICAL_WATTS)

    Returns:
        dict with keys: f1, mae, energy_error_pct, kwh_actual, kwh_predicted
    """
    watts_map = on_watts or TYPICAL_WATTS
    on_w = watts_map.get(appliance, 100)

    # F1
    f1 = f1_score(y_true_state, y_pred_state, zero_division=0)

    # MAE between actual and reconstructed predicted power
    pred_watts = y_pred_state * on_w
    mae = mean_absolute_error(true_watts, pred_watts)

    # Energy error  (1-min samples -> kWh: watts / 60 / 1000)
    kwh_true = float(true_watts.sum()) / 60 / 1000
    kwh_pred = float(pred_watts.sum()) / 60 / 1000
    energy_err = (abs(kwh_pred - kwh_true) / kwh_true * 100) if kwh_true > 0 else 0.0

    return {
        "f1":               round(f1,          4),
        "mae":              round(mae,          2),
        "energy_error_pct": round(energy_err,   2),
        "kwh_actual":       round(kwh_true,     4),
        "kwh_predicted":    round(kwh_pred,     4),
    }


def evaluate_all(
    predictions: dict,
    test_df:     pd.DataFrame,
    on_watts:    dict = None,
) -> pd.DataFrame:
    """
    Evaluate all (appliance, model) combinations.

    Args:
        predictions : {appliance: {model_name: pd.Series of predicted 0/1}}
        test_df     : test DataFrame with actual states and power readings
        on_watts    : optional {appliance: watts} dict

    Returns:
        DataFrame with one row per (appliance, model).
    """
    watts_map = on_watts or TYPICAL_WATTS
    rows = []
    for app, model_preds in predictions.items():
        true_state = test_df.get(f"{app}_state", pd.Series(dtype=float))
        true_watts = test_df.get(app,             pd.Series(dtype=float))

        if true_state.empty:
            print(f"  Warning: no ground truth for {app} — skipping")
            continue

        for model_name, pred_state in model_preds.items():
            common = true_state.index.intersection(pred_state.index)
            y_true = true_state.loc[common]
            y_pred = pred_state.loc[common]
            w_true = true_watts.loc[common] if not true_watts.empty else y_true * watts_map.get(app, 0)

            metrics = evaluate_appliance(y_true, y_pred, w_true, app, on_watts=watts_map)
            rows.append({"appliance": app, "model": model_name, **metrics})

    return pd.DataFrame(rows)


def print_results_table(results_df: pd.DataFrame):
    """Pretty-print the results table to the console."""
    w = 72
    print("\n" + "=" * w)
    print("NILM EVALUATION RESULTS")
    print("=" * w)
    print(f"{'Appliance':<20} {'Model':<22} {'F1':>6} {'MAE(W)':>8} {'Err%':>7}")
    print("-" * w)
    for _, row in results_df.iterrows():
        print(f"{row['appliance']:<20} {row['model']:<22} "
              f"{row['f1']:>6.3f} {row['mae']:>8.1f} {row['energy_error_pct']:>7.1f}")
    print("=" * w)


def save_results(
    results_df:       pd.DataFrame,
    predictions_dict: dict,
    test_df:          pd.DataFrame,
) -> pd.DataFrame:
    """
    Save metrics.csv and predictions.csv to results/.

    predictions.csv columns:
      timestamp, total,
      <app>_actual, <app>_state,
      <app>_Random Forest, <app>_XGBoost, <app>_Comb. Optimization,
      (repeated for every appliance)
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Metrics
    results_df.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    print(f"\n[OK] Saved: results/metrics.csv")

    # Wide predictions table
    pred_df = test_df[["total"]].copy()
    for app, model_preds in predictions_dict.items():
        if app in test_df.columns:
            pred_df[f"{app}_actual"] = test_df[app]
        if f"{app}_state" in test_df.columns:
            pred_df[f"{app}_state"]  = test_df[f"{app}_state"]
        for model_name, series in model_preds.items():
            pred_df[f"{app}_{model_name}"] = series.reindex(pred_df.index)

    pred_df.to_csv(RESULTS_DIR / "predictions.csv")
    print(f"[OK] Saved: results/predictions.csv  ({len(pred_df):,} rows)")
    return pred_df


if __name__ == "__main__":
    print("evaluate.py — run via train_and_evaluate.py")

