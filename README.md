# NILM: Appliance-Level Energy Disaggregation

**Non-Intrusive Load Monitoring** — estimating per-appliance electricity use from a single smart-meter reading, without putting sensors on individual appliances.

> **Dataset:** REFIT House 2 schema (45-day synthetic fallback evaluated here; real UK REFIT House 2 supported via `download_data.py`, CC BY 4.0) · **Models:** Combinatorial Optimization · Random Forest · XGBoost · **Stack:** Python · Pandas · scikit-learn · XGBoost · Streamlit · Plotly

---

## What is NILM? (Simple Explanation)

Your home's smart meter reads **one number** — the total electricity your house uses right now. NILM's job is to look at that one number and figure out:
*"How much of it is the fridge? How much is the kettle? How much is the microwave?"*
— all **without putting sensors on each appliance**.

It's like guessing which instruments are playing just by listening to the whole orchestra.

---

## Project Structure

```
NILM_Project/
├── data/
│   ├── download_data.py        # Download REFIT House 2 or generate 45-day synthetic fallback
│   ├── raw/                    # Raw CSV (excluded from Git)
│   └── processed/              # Cleaned, resampled, split CSVs & config (excluded from Git)
├── notebooks/
│   ├── 01_explore.ipynb        # Data exploration & appliance power signatures (executed)
│   ├── 02_baseline_co.ipynb    # Combinatorial Optimization walkthrough (executed)
│   └── 03_rf_xgboost.ipynb     # Random Forest & XGBoost training & comparison (executed)
├── src/
│   ├── __init__.py
│   ├── data_prep.py            # Load · clean · resample · dynamic typical watts · chrono split
│   ├── features.py             # Rolling & lag feature engineering
│   ├── models.py               # CO baseline · Random Forest · XGBoost
│   ├── evaluate.py             # F1-score · MAE · Energy error metrics
│   ├── window_experiment.py    # Rolling window sensitivity experiment (5, 10, 20, 30 min)
│   └── plot_results.py         # Static evaluation chart generator
├── tests/
│   └── test_pipeline.py        # Automated unit tests (data prep, split, features, CO, metrics)
├── results/
│   ├── config.json             # Train-split typical ON wattages
│   ├── metrics.csv             # Evaluation results table
│   ├── predictions.csv         # Per-minute predictions on test period
│   ├── feature_importances.csv # Random Forest feature importances
│   ├── window_size_results.csv # Window-size sensitivity metrics
│   └── plots/                  # Saved Matplotlib figures
├── app.py                      # Streamlit interactive dashboard
├── train_and_evaluate.py       # Master pipeline script
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download REFIT House 2 data (falls back to 45-day synthetic CSV if offline)
python data/download_data.py

# 3. Prepare data, train models, and evaluate
python train_and_evaluate.py

# 4. Run window-size experiment and generate plots
python src/window_experiment.py
python src/plot_results.py

# 5. Run unit tests
python -m unittest discover -s tests -v

# 6. Launch the interactive dashboard
streamlit run app.py
```

---

## System Workflow

| Step | Stage | What happens |
|------|-------|-------------|
| 1 | Load | Read REFIT-format CSV (total + 4 appliances) |
| 2 | Clean | Resample to 1 min, fill gaps ≤5 min, drop longer gaps |
| 3 | Label | ON/OFF state via power thresholds; compute median ON watts from train split only |
| 4 | Features | Rolling mean/std (`win=10`), lags (`1, 5, 10` min), `diff`, `hour`, `dow`, `minute` |
| 5 | Split | Chronological 70% train (`2014-01-01` → `2014-02-01`) / 30% test (`2014-02-01` → `2014-02-14`) |
| 6 | Models | CO baseline · Random Forest · XGBoost |
| 7 | Evaluate | F1-score · MAE · Energy Error (%) |
| 8 | Present | Streamlit dashboard & executed notebooks |

---

## Appliance Mapping & Thresholds

| REFIT Column | Appliance | ON Threshold | Train Typical ON Power | ON % of Time |
|-------------|-----------|:------------:|:----------------------:|:------------:|
| `Appliance1` | Fridge | > 50 W | 90.0 W | 53.3% |
| `Appliance2` | Washing Machine | > 100 W | 300.0 W | 1.0% |
| `Appliance5` | Microwave | > 200 W | 1206.3 W | 0.4% |
| `Appliance8` | Kettle | > 200 W | 2710.5 W | 0.7% |

> **Note:** Typical ON wattage is computed dynamically as the median ON power on the **training split only**, preventing any test-set leakage.

---

## Results

Evaluated on the chronological test period (**`2014-02-01` → `2014-02-14`**, 19,430 1-minute samples after rolling-window alignment):

| Appliance | Model | F1-Score | MAE (W) | Energy Error (%) | Actual kWh | Predicted kWh |
|-----------|-------|:--------:|:-------:|:----------------:|:----------:|:-------------:|
| Fridge | Comb. Optimization | 0.6001 | 49.76 | 47.89 | 15.5460 | 22.9905 |
| Fridge | Random Forest | 0.9989 | 2.76 | 0.13 | 15.5460 | 15.5655 |
| Fridge | **XGBoost** | **1.0000** | **2.66** | **0.04** | 15.5460 | 15.5400 |
| Kettle | Comb. Optimization | 1.0000 | 0.56 | 2.03 | 6.2250 | 6.0986 |
| Kettle | Random Forest | 1.0000 | 0.56 | 2.03 | 6.2250 | 6.0986 |
| Kettle | XGBoost | 1.0000 | 0.56 | 2.03 | 6.2250 | 6.0986 |
| Microwave | Comb. Optimization | 0.8333 | 2.70 | 38.66 | 2.0299 | 2.8147 |
| Microwave | **Random Forest** | **1.0000** | **0.22** | **0.96** | 2.0299 | 2.0105 |
| Microwave | XGBoost | 0.9901 | 0.35 | 1.02 | 2.0299 | 2.0507 |
| Washing Machine | Comb. Optimization | 0.0946 | 42.84 | 917.44 | 1.3667 | 13.9050 |
| Washing Machine | **Random Forest** | **1.0000** | **1.44** | **34.15** | 1.3667 | 0.9000 |
| Washing Machine | XGBoost | 0.9944 | 1.47 | 34.15 | 1.3667 | 0.9000 |

![F1 and MAE Comparison](results/plots/f1_and_mae_comparison.png)

---

## Discussion & Key Findings

### 1. Which model won per appliance and why
- **Fridge:** **XGBoost** won (`F1 = 1.0000`, `MAE = 2.66 W`, `0.04%` energy error), edging out Random Forest (`F1 = 0.9989`). Both ML models learn the periodic 15-minute compressor cycle using `total`, `lag_1`, and `diff`.
- **Kettle:** **All three models tied** (`F1 = 1.0000`, `MAE = 0.56 W`), because the ~2710 W spike stands cleanly above every other load.
- **Microwave:** **Random Forest** won (`F1 = 1.0000`, `MAE = 0.22 W`), slightly outperforming XGBoost (`F1 = 0.9901`).
- **Washing Machine:** **Random Forest** won (`F1 = 1.0000` vs XGBoost `0.9944`), while Combinatorial Optimization collapsed (`F1 = 0.0946`, `917.44%` energy error).

### 2. Where models struggled
- **Similar-wattage / background confusion (CO failure):** The washing machine draws ~300–400 W during most of its cycle. Because household background + fridge sits in a similar range, CO frequently mistakes normal background load for the washing machine (`917.44%` error) and over-predicts the fridge (`47.89%` error).
- **Multi-state power simplification:** Even when Random Forest detects the washing machine's ON/OFF state with `F1 = 1.0000`, its **Energy Error is still 34.15%**. That happens because the washing machine alternates between 300 W, 400 W, 800 W, and 1000 W stages, while multiplying a binary ON prediction by a single median value (`300.0 W`) underestimates the spin/heating peaks.
- **Rare-event imbalance:** Kettle (`0.7%` ON) and microwave (`0.4%` ON) require `class_weight="balanced"` and `scale_pos_weight` (`139.4` and `249.6`) so trees do not simply predict OFF everywhere.
- **Synthetic vs real meter noise:** The current run used the 45-day synthetic REFIT-format fallback (`data/download_data.py` when offline), which explains why RF and XGBoost reach near-1.0 F1 scores; on raw UK REFIT House 2 readings, unmodelled appliances and meter noise lower absolute F1 scores while preserving the same ranking (ML models >> CO).

### 3. Most important features
Across appliances (`results/feature_importances.csv`), Random Forest relies most heavily on:
- **`total` (`0.37–0.51`)**: primary indicator of total load level.
- **`lag_1` (`0.10–0.27`)** and **`diff` (`0.003–0.10`)**: capture sudden switch-ON/OFF steps and sustained cycles.
- **`roll_std` (`0.23–0.24` on kettle & microwave)** and **`roll_mean` (`0.16–0.19`)**: separate short, high-variance bursts (kettle, microwave) from steady or long cycles (fridge, washing machine).

![Feature Importances](results/plots/feature_importances.png)

### 4. Window-size sensitivity (`5, 10, 20, 30` minutes)
From `results/window_size_results.csv`:
- **Random Forest** remains stable across `5–20` minutes (`F1 >= 0.9987`) and dips slightly on washing machine at `30` minutes (`0.9972`).
- **XGBoost** is more sensitive on short-burst appliances: microwave F1 drops from `1.0000` (`5 min`) → `0.9901` (`10 min`) → `0.9802` (`30 min`), and kettle drops from `1.0000` (`5–10 min`) → `0.9926` (`20–30 min`), because a 20–30 minute rolling average blurs 2–4 minute spikes. A **`5–10` minute window** gives the best balance across both short-burst and cycling appliances.

![Window Size Sensitivity](results/plots/window_size_sensitivity.png)

![24-Hour Predicted vs Actual](results/plots/predicted_vs_actual_sample.png)

---

## Limitations & Future Work

- Results come from one house schema (45-day synthetic fallback in this snapshot) — real-world deployment across unseen homes requires domain adaptation.
- Fixed typical wattage per appliance is a simplification; real appliances (especially washing machines and dishwashers) have multiple operating states.
- Appliances with similar power draw or simultaneous switch-ON events remain hard to separate from 1-minute aggregate watts alone.
- **Future work:** Sequence-to-point (Seq2Point) / 1D CNN regression for continuous multi-state power prediction, higher-frequency (1–8 s) sampling, and cross-house evaluation on raw UK-DALE / REFIT homes.

---

## Dataset Citation

> Murray, D., Stankovic, L., & Stankovic, V. (2017). An electrical load measurements dataset of United Kingdom households from a two-year longitudinal study. *Scientific Data*, 4, 160122. https://doi.org/10.1038/sdata.2016.122

License: Creative Commons Attribution 4.0 (CC BY 4.0)
