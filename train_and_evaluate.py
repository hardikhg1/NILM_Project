"""
train_and_evaluate.py
---------------------
Master script — runs the complete NILM pipeline end-to-end:

  1. Load processed train / test splits
  2. Build feature matrices (rolling stats, lags, time features)
  3. Run Combinatorial Optimization (no training needed)
  4. Train Random Forest and XGBoost per appliance
  5. Evaluate: F1-score, MAE, energy error
  6. Save results/metrics.csv and results/predictions.csv
  7. Save trained models to results/models/
  8. Print feature importances

Usage (from project root):
    python train_and_evaluate.py

Prerequisite:
    python data/download_data.py    # then
    python src/data_prep.py         # (or let this script call prepare_data)
"""

import sys
from pathlib import Path

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent))

import json
import pandas as pd

from src.features  import make_features
from src.models    import (combinatorial_optimization, train_models,
                            save_models)
from src.evaluate  import (evaluate_all, print_results_table, save_results)
from src.data_prep import prepare_data, load_typical_watts, APPLIANCES

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR   = Path("results")


def ensure_processed_data():
    """Run data_prep if the processed splits are missing."""
    if not (PROCESSED_DIR / "train.csv").exists():
        print("[!] Processed data not found — running data_prep.py ...")
        prepare_data()
    else:
        print("[OK] Processed data found.")


def main():
    sep = "=" * 65
    print(sep)
    print("NILM PIPELINE — Training & Evaluation")
    print(sep)

    # ── 0. Make sure processed data exists ────────────────────────────────
    ensure_processed_data()

    # ── 1. Load splits & typical wattages ─────────────────────────────────
    print("\n[1] Loading processed splits ...")
    train_df = pd.read_csv(
        PROCESSED_DIR / "train.csv",
        parse_dates=["timestamp"], index_col="timestamp",
    )
    test_df = pd.read_csv(
        PROCESSED_DIR / "test.csv",
        parse_dates=["timestamp"], index_col="timestamp",
    )
    typical_watts = load_typical_watts(PROCESSED_DIR / "config.json")
    print(f"    Train : {len(train_df):,} rows | Test : {len(test_df):,} rows")
    print(f"    Typical watts (from train): {typical_watts}")

    # ── 2. Feature engineering ────────────────────────────────────────────
    print("\n[2] Building feature matrices ...")
    X_train = make_features(train_df)
    X_test  = make_features(test_df)
    print(f"    {X_train.shape[1]} features x "
          f"{len(X_train):,} train / {len(X_test):,} test rows")
    print(f"    Feature names : {list(X_train.columns)}")

    # Align raw DataFrames to feature index (rolling window drops first rows)
    train_aligned = train_df.loc[X_train.index]
    test_aligned  = test_df.loc[X_test.index]

    # ── 3. Combinatorial Optimization ────────────────────────────────────
    print("\n[3] Running Combinatorial Optimization ...")
    co_preds = combinatorial_optimization(test_aligned["total"], on_watts=typical_watts)
    print(f"    CO prediction shape : {co_preds.shape}")

    # ── 4. Random Forest & XGBoost ────────────────────────────────────────
    print("\n[4] Training Random Forest and XGBoost per appliance ...")
    ml_models    = {}
    ml_test_pred = {}

    for app in APPLIANCES:
        state_col = f"{app}_state"
        if state_col not in train_aligned.columns:
            print(f"    Skipping {app} (no labels in training data)")
            continue

        y_train = train_aligned[state_col]

        models          = train_models(X_train, y_train, app)
        ml_models[app]  = models
        ml_test_pred[app] = {}

        for name, model in models.items():
            pred = pd.Series(model.predict(X_test), index=X_test.index)
            ml_test_pred[app][name] = pred

    # ── 5. Merge all predictions ──────────────────────────────────────────
    print("\n[5] Merging predictions ...")
    all_predictions = {}
    for app in APPLIANCES:
        preds = {}
        if app in co_preds.columns:
            preds["Comb. Optimization"] = co_preds[app]
        if app in ml_test_pred:
            preds.update(ml_test_pred[app])
        all_predictions[app] = preds

    # ── 6. Evaluate ───────────────────────────────────────────────────────
    print("\n[6] Evaluating ...")
    results_df = evaluate_all(all_predictions, test_aligned, on_watts=typical_watts)
    print_results_table(results_df)

    # ── 7. Save results ───────────────────────────────────────────────────
    print("\n[7] Saving results ...")
    RESULTS_DIR.mkdir(exist_ok=True)
    pred_df = save_results(results_df, all_predictions, test_aligned)
    save_models(ml_models)
    with open(RESULTS_DIR / "config.json", "w") as f:
        json.dump({"TYPICAL_WATTS": typical_watts}, f, indent=2)

    # ── 8. Feature importances ────────────────────────────────────────────
    print("\n[8] Top-5 Random Forest feature importances:")
    imp_rows = []
    for app, models in ml_models.items():
        rf = models.get("Random Forest")
        if rf is None:
            continue
        imp = pd.Series(rf.feature_importances_,
                        index=X_train.columns).sort_values(ascending=False)
        for feat, val in imp.items():
            imp_rows.append({"appliance": app, "feature": feat, "importance": round(float(val), 4)})
        print(f"\n  {app}:")
        for feat, val in imp.head(5).items():
            print(f"    {feat:<12}  {val:.3f}")

    if imp_rows:
        pd.DataFrame(imp_rows).to_csv(RESULTS_DIR / "feature_importances.csv", index=False)
        print(f"\n[OK] Saved: results/feature_importances.csv")

    print(f"\n{sep}")
    print("PIPELINE COMPLETE")
    print(f"  metrics.csv     -> {RESULTS_DIR / 'metrics.csv'}")
    print(f"  predictions.csv -> {RESULTS_DIR / 'predictions.csv'}")
    print(f"  models/         -> {RESULTS_DIR / 'models/'}")
    print(sep)

    return results_df, pred_df


if __name__ == "__main__":
    results_df, pred_df = main()

