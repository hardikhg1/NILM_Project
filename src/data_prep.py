"""
data_prep.py
------------
Step 1 of the NILM pipeline:
  - Load raw REFIT House 2 CSV
  - Map REFIT appliance columns to meaningful names
  - Resample to 1-minute intervals (mean aggregation)
  - Interpolate short gaps (<=5 min), drop longer gaps
  - Add binary ON/OFF labels per appliance
  - Chronological 70/30 train/test split
  - Save cleaned data to data/processed/

Simple English:
  We read raw electricity readings (one every ~8 seconds),
  average them into 1-minute buckets, fill tiny gaps, and
  mark each minute as appliance ON(1) or OFF(0).

REFIT House 2 Appliance Mapping (verified from power profiles):
  Appliance1 -> fridge          (mean ~88 W when ON,  ON 40% of time)
  Appliance2 -> washing_machine (mean ~856 W when ON, ON 1.7%)
  Appliance5 -> microwave       (mean ~588 W when ON, ON 0.5%)
  Appliance8 -> kettle          (mean ~2335 W when ON, ON 0.9%)
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).parent.parent
RAW_DIR       = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# ── REFIT column mapping ───────────────────────────────────────────────────
REFIT_COL_MAP = {
    "Aggregate":  "total",
    "Appliance1": "fridge",
    "Appliance2": "washing_machine",
    "Appliance5": "microwave",
    "Appliance8": "kettle",
}

# ── Appliance ON/OFF thresholds (watts) ───────────────────────────────────
# If power > threshold  =>  appliance is ON.
# Chosen by inspecting power histograms (see notebook 01_explore.ipynb).
ON_THRESHOLDS = {
    "fridge":          50,    # Fridge compressor kicks in above ~50 W
    "kettle":          200,   # Kettle at full power ~2800 W; 200 W is a safe gate
    "microwave":       200,   # Microwave at full power ~1200 W
    "washing_machine": 100,   # Washing machine above 100 W = active cycle
}

# Default typical ON wattage (fallback if not computed from training data)
DEFAULT_TYPICAL_WATTS = {
    "fridge":          90,
    "kettle":          2800,
    "microwave":       1200,
    "washing_machine": 400,
}

TYPICAL_WATTS = DEFAULT_TYPICAL_WATTS.copy()

APPLIANCES = list(ON_THRESHOLDS.keys())


def compute_typical_watts(train_df: pd.DataFrame) -> dict:
    """
    Estimate each appliance's typical ON wattage from the TRAINING split only
    (median power when state == 1), avoiding any test-set data leakage.
    """
    watts = {}
    for app in APPLIANCES:
        state_col = f"{app}_state"
        if app in train_df.columns and state_col in train_df.columns:
            on_vals = train_df.loc[train_df[state_col] == 1, app]
            if len(on_vals) > 0:
                watts[app] = round(float(on_vals.median()), 1)
                continue
        watts[app] = DEFAULT_TYPICAL_WATTS[app]
    return watts


def load_typical_watts(config_path: Path = None) -> dict:
    """Load typical ON wattages from processed config.json, or return defaults."""
    for candidate in ([config_path] if config_path else []) + [
        ROOT / "results" / "config.json",
        PROCESSED_DIR / "config.json",
    ]:
        if candidate and candidate.exists():
            with open(candidate) as f:
                data = json.load(f)
            if "TYPICAL_WATTS" in data:
                return data["TYPICAL_WATTS"]
    return DEFAULT_TYPICAL_WATTS.copy()


# ── Helper functions ───────────────────────────────────────────────────────

def load_and_resample(path: Path = None, freq: str = "1min") -> pd.DataFrame:
    """
    Load REFIT House 2 CSV and resample to 1-minute intervals.

    Why resample?
      Raw REFIT data has a reading every ~8 seconds (too granular for ML).
      We average each minute's readings into one row.
      This shrinks 259 k rows to ~27 k rows — still rich enough for learning.

    Args:
        path : Path to CSV. Defaults to data/raw/CLEAN_House2.csv
        freq : Target pandas frequency string (default '1min')

    Returns:
        DataFrame with DatetimeIndex at 1-minute intervals
    """
    if path is None:
        path = RAW_DIR / "CLEAN_House2.csv"

    print(f"Loading: {path.name}")
    df = pd.read_csv(
        path,
        parse_dates=["Time"],
        index_col="Time",
        low_memory=False,
    )
    df.index.name = "timestamp"

    # Rename columns to human-readable appliance names
    df = df.rename(columns=REFIT_COL_MAP)

    # Keep only columns we need
    cols_needed  = ["total"] + APPLIANCES
    cols_present = [c for c in cols_needed if c in df.columns]
    df = df[cols_present]

    print(f"  Raw rows        : {len(df):,}")

    # Resample: mean within each 1-minute bucket
    df = df.resample(freq).mean()

    # Interpolate short gaps (<=5 consecutive missing minutes);
    # rows that are STILL NaN after that are dropped.
    df = df.interpolate(method="time", limit=5)
    df = df.dropna()

    print(f"  After resample  : {len(df):,} rows")
    print(f"  Date range      : {df.index[0]} -> {df.index[-1]}")
    return df


def add_on_off_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add binary ON/OFF labels for every appliance.

    Creates a new column '<appliance>_state':
      1 = ON  (power > threshold)
      0 = OFF (power <= threshold)

    Why use a threshold and not raw wattage?
      Our core task is ON/OFF classification.
      Once we know the state, we multiply by TYPICAL_WATTS to estimate power.
    """
    print("\nAppliance ON/OFF thresholds:")
    for app in APPLIANCES:
        if app in df.columns:
            thr = ON_THRESHOLDS[app]
            df[f"{app}_state"] = (df[app] > thr).astype(int)
            on_pct = df[f"{app}_state"].mean() * 100
            print(f"  {app:<20}  threshold={thr:>4} W   ON={on_pct:.1f}% of time")
    return df


def chrono_split(df: pd.DataFrame, train_frac: float = 0.7):
    """
    Chronological 70/30 split — first 70 % = train, last 30 % = test.

    Why NOT random split?
      Random split lets the model 'see' minutes right next to test minutes
      (e.g. minute 100 in train, minute 101 in test).  That inflates scores.
      A time-based split is honest: train on past, test on future.

    Returns:
        (train_df, test_df)
    """
    cut   = int(len(df) * train_frac)
    train = df.iloc[:cut]
    test  = df.iloc[cut:]
    print(f"\nChronological split (70 / 30):")
    print(f"  Train : {len(train):>6,} rows  "
          f"({train.index[0].date()} -> {train.index[-1].date()})")
    print(f"  Test  : {len(test):>6,} rows  "
          f"({test.index[0].date()} -> {test.index[-1].date()})")
    return train, test


def prepare_data(raw_csv: Path = None) -> tuple:
    """
    Full data preparation pipeline.

    Steps:
      1. Load & resample
      2. Add ON/OFF labels
      3. Chronological split
      4. Save clean_data.csv, train.csv, test.csv, config.json

    Returns:
        (full_df, train_df, test_df)
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df          = load_and_resample(raw_csv)
    df          = add_on_off_labels(df)
    train, test = chrono_split(df)
    typical_watts = compute_typical_watts(train)

    print("\nTypical ON wattage (median from train split):")
    for app, w in typical_watts.items():
        print(f"  {app:<20}  {w:>6.1f} W")

    # Save splits
    df.to_csv(PROCESSED_DIR    / "clean_data.csv")
    train.to_csv(PROCESSED_DIR / "train.csv")
    test.to_csv(PROCESSED_DIR  / "test.csv")

    # Save config so other scripts know thresholds & mappings
    config = {
        "ON_THRESHOLDS": ON_THRESHOLDS,
        "TYPICAL_WATTS": typical_watts,
        "APPLIANCES":    APPLIANCES,
        "REFIT_COL_MAP": REFIT_COL_MAP,
    }
    with open(PROCESSED_DIR / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n[OK] Saved to {PROCESSED_DIR}/")
    print(f"     clean_data.csv  ({len(df):,} rows)")
    print(f"     train.csv       ({len(train):,} rows)")
    print(f"     test.csv        ({len(test):,} rows)")
    return df, train, test


if __name__ == "__main__":
    df, train, test = prepare_data()
    print("\nSample (first 3 rows):")
    print(df.head(3).to_string())

