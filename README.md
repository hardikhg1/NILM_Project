# NILM: Appliance-Level Energy Disaggregation

**Non-Intrusive Load Monitoring** — estimating per-appliance electricity use from a single smart-meter reading, without putting sensors on individual appliances.

> **Dataset:** REFIT House 2 (UK, CC BY 4.0) · **Models:** Combinatorial Optimization · Random Forest · XGBoost · **Stack:** Python · Pandas · scikit-learn · XGBoost · Streamlit · Plotly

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
│   ├── raw/                   # REFIT House 2 CSV  (excluded from Git — large file)
│   └── processed/             # Cleaned, resampled, split data (excluded from Git)
├── notebooks/
│   ├── 01_explore.ipynb       # Data exploration & appliance power signatures
│   ├── 02_baseline_co.ipynb   # Combinatorial Optimization walkthrough
│   └── 03_rf_xgboost.ipynb    # Random Forest & XGBoost training & comparison
├── src/
│   ├── __init__.py
│   ├── data_prep.py           # Load · clean · resample · split
│   ├── features.py            # Rolling & lag feature engineering
│   ├── models.py              # CO baseline · Random Forest · XGBoost
│   └── evaluate.py            # F1-score · MAE · Energy error metrics
├── results/
│   ├── metrics.csv            # Evaluation results table
│   ├── predictions.csv        # Per-minute predictions on test period
│   └── plots/                 # Saved figures
├── data/
│   └── download_data.py       # Download REFIT or generate synthetic data
├── app.py                     # Streamlit interactive dashboard
├── train_and_evaluate.py      # Master pipeline script
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download REFIT data (or generate synthetic)
python data/download_data.py

# 3. Run the full pipeline (data prep → features → training → evaluation)
python train_and_evaluate.py

# 4. Launch the interactive dashboard
streamlit run app.py
```

---

## System Workflow

| Step | Stage | What happens |
|------|-------|-------------|
| 1 | Load | Read REFIT House 2 (total + 4 appliances) |
| 2 | Clean | Resample to 1 min, fill gaps ≤5 min, drop longer gaps |
| 3 | Label | ON/OFF state via power thresholds per appliance |
| 4 | Features | Rolling mean/std, lags (1, 5, 10 min), diff, hour, day-of-week |
| 5 | Split | 70% train (chronological), 30% test — no data leakage |
| 6 | Models | CO baseline · Random Forest · XGBoost |
| 7 | Evaluate | F1-score · MAE · Energy Error |
| 8 | Present | Streamlit dashboard |

---

## Appliance Mapping (REFIT House 2)

| REFIT Column | Appliance | Typical ON power | ON % of time |
|-------------|-----------|-----------------|-------------|
| Appliance1 | Fridge | ~90 W | 40% |
| Appliance2 | Washing Machine | ~400 W avg | 2.6% |
| Appliance5 | Microwave | ~588 W | 0.6% |
| Appliance8 | Kettle | ~2335 W | 1.3% |

---

## Models

### 1. Combinatorial Optimization (baseline)
Tries all 2^4 = 16 ON/OFF combinations per minute; picks the one whose summed wattage is closest to the meter reading. No training needed — just physics.

### 2. Random Forest
100 decision trees, `class_weight="balanced"` to handle class imbalance (appliances are OFF most of the time).

### 3. XGBoost
Gradient-boosted trees, `scale_pos_weight` for imbalance. Usually more accurate on tabular features.

---

## Evaluation Metrics

| Metric | What it measures |
|--------|----------------|
| **F1-score** | Quality of ON/OFF detection (beats accuracy for rare events like kettle use) |
| **MAE (W)** | Mean absolute error between predicted and actual power |
| **Energy Error (%)** | `\|predicted kWh − actual kWh\| / actual kWh × 100` |

---

## Results

> *(Filled in after running the pipeline — see `results/metrics.csv`)*

| Appliance | Model | F1-Score | MAE (W) | Energy Error (%) |
|-----------|-------|:--------:|:-------:|:----------------:|
| Fridge | Comb. Optimization | — | — | — |
| Fridge | Random Forest | — | — | — |
| Fridge | XGBoost | — | — | — |
| Kettle | Comb. Optimization | — | — | — |
| Kettle | Random Forest | — | — | — |
| Kettle | XGBoost | — | — | — |
| Microwave | Comb. Optimization | — | — | — |
| Microwave | Random Forest | — | — | — |
| Microwave | XGBoost | — | — | — |
| Washing Machine | Comb. Optimization | — | — | — |
| Washing Machine | Random Forest | — | — | — |
| Washing Machine | XGBoost | — | — | — |

---

## Limitations & Future Work

- Results come from one house — may not generalise across homes or seasons
- Fixed typical wattage is a simplification; real appliances have multiple states
- Appliances with similar power or overlapping use are hard to separate
- **Future:** 1D CNN / Seq2Point deep learning, multi-state modelling, more houses

---

## Dataset Citation

> Murray, D., Stankovic, L., & Stankovic, V. (2017). An electrical load measurements dataset of United Kingdom households from a two-year longitudinal study. *Scientific Data*, 4, 160122. https://doi.org/10.1038/sdata.2016.122

License: Creative Commons Attribution 4.0 (CC BY 4.0)

