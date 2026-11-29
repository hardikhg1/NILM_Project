"""
models.py
---------
Step 3 of the NILM pipeline — three models:

  Model 1 | Combinatorial Optimization (CO) — the baseline
    No ML training.  For every minute, tries every ON/OFF combination
    of appliances (2^4 = 16 total) and picks the one whose summed
    typical wattage is closest to the measured total.
    Simple, interpretable, but blind to time-of-day context.

  Model 2 | Random Forest
    Ensemble of 100 decision trees trained PER APPLIANCE to predict
    ON (1) or OFF (0) from the window features.
    class_weight='balanced' handles the fact that most appliances
    are OFF most of the time.

  Model 3 | XGBoost
    Gradient-boosted trees: each new tree corrects the errors of
    the previous ones.  Usually more accurate than RF on tabular data.
    scale_pos_weight handles class imbalance.

Simple English:
  CO  = looking up the closest combo in a table — no learning.
  RF  = asking 100 people and taking a majority vote.
  XGB = asking experts who each specialise in cases the last one got wrong.
"""

import itertools
import numpy as np
import pandas as pd
from pathlib import Path
import joblib

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

ROOT       = Path(__file__).parent.parent
MODELS_DIR = ROOT / "results" / "models"

# Typical ON wattage per appliance (median-when-ON from REFIT House 2).
# Used by the CO model and for converting predicted state -> predicted watts.
TYPICAL_WATTS = {
    "fridge":          90,
    "kettle":          2335,
    "microwave":       588,
    "washing_machine": 400,
}


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL 1 : Combinatorial Optimization
# ══════════════════════════════════════════════════════════════════════════════

def combinatorial_optimization(
    total:    pd.Series,
    on_watts: dict = None,
) -> pd.DataFrame:
    """
    For every minute, choose the ON/OFF combination of appliances
    whose total wattage is closest to the measured aggregate power.

    Args:
        total    : Series of total power readings (W), DatetimeIndex
        on_watts : {appliance: typical_ON_watts}.
                   Defaults to TYPICAL_WATTS.

    Returns:
        DataFrame of predicted 0/1 states, one column per appliance.
    """
    if on_watts is None:
        on_watts = TYPICAL_WATTS

    names  = list(on_watts.keys())
    watts  = np.array([on_watts[n] for n in names])

    # All 2^N ON/OFF combinations
    combos       = np.array(list(itertools.product([0, 1], repeat=len(names))))
    combo_powers = combos @ watts              # shape: (2^N,)

    # For each minute find the closest combo
    total_arr = total.values[:, None]          # shape: (T, 1)
    diffs     = np.abs(total_arr - combo_powers[None, :])  # (T, 2^N)
    best_idx  = diffs.argmin(axis=1)           # (T,)

    pred = pd.DataFrame(combos[best_idx], index=total.index, columns=names)
    return pred


# ══════════════════════════════════════════════════════════════════════════════
#  MODELS 2 & 3 : Random Forest  and  XGBoost  (trained per appliance)
# ══════════════════════════════════════════════════════════════════════════════

def train_models(
    X_train:   pd.DataFrame,
    y_train:   pd.Series,
    appliance: str,
) -> dict:
    """
    Train Random Forest and XGBoost for a single appliance.

    Why per-appliance?
      Each appliance has different power patterns, different class balance,
      and different time-of-day rhythms.  Separate models work better
      than one giant multi-output model.

    Args:
        X_train   : feature matrix from features.py
        y_train   : binary labels (0=OFF, 1=ON) for this appliance
        appliance : name string — used only for logging

    Returns:
        {"Random Forest": rf_model, "XGBoost": xgb_model}
    """
    n_pos      = int((y_train == 1).sum())
    n_neg      = int((y_train == 0).sum())
    pos_weight = n_neg / max(n_pos, 1)         # for XGBoost

    print(f"\n  [{appliance}]  ON={n_pos:,}  OFF={n_neg:,}  "
          f"pos_weight={pos_weight:.1f}")

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        class_weight="balanced",   # up-weights the minority ON class
        n_jobs=-1,                 # use all CPU cores
        random_state=42,
    )
    rf.fit(X_train, y_train)
    print(f"    Random Forest  trained")

    # XGBoost
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
    )
    xgb.fit(X_train, y_train)
    print(f"    XGBoost        trained")

    return {"Random Forest": rf, "XGBoost": xgb}


# ── Persistence helpers ────────────────────────────────────────────────────

def save_models(models_per_appliance: dict, out_dir: Path = None):
    """Persist trained models to disk with joblib."""
    if out_dir is None:
        out_dir = MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for app, model_dict in models_per_appliance.items():
        for name, model in model_dict.items():
            fname = f"{app}_{name.replace(' ', '_')}.pkl"
            joblib.dump(model, out_dir / fname)
    print(f"\n[OK] Models saved -> {out_dir}/")


def load_models(appliances: list, model_names: list,
                in_dir: Path = None) -> dict:
    """Load persisted models from disk."""
    if in_dir is None:
        in_dir = MODELS_DIR
    models = {}
    for app in appliances:
        models[app] = {}
        for name in model_names:
            fname = f"{app}_{name.replace(' ', '_')}.pkl"
            path  = in_dir / fname
            if path.exists():
                models[app][name] = joblib.load(path)
    return models


if __name__ == "__main__":
    # Smoke test: CO on 10 synthetic minutes
    idx   = pd.date_range("2014-01-01", periods=10, freq="1min")
    total = pd.Series([100, 2900, 90, 1200, 90, 2800, 90, 400, 90, 100],
                      index=idx)
    preds = combinatorial_optimization(total)
    print("CO predictions on 10 synthetic rows:")
    print(preds.to_string())

