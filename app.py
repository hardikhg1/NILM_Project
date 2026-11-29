"""
app.py — NILM Streamlit Dashboard
-----------------------------------
Interactive dashboard for the NILM project.

Dashboard sections (PDF Section 8):
  Sidebar  : choose appliance, model, date range
  Metrics  : F1-score, MAE, energy error for selected combination
  Chart    : Total power vs Actual vs Predicted  (Plotly, interactive)
  State    : ON/OFF detection detail
  Table    : Full results for all models x appliances
  Energy   : Bar chart of estimated energy share per appliance

Run:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NILM Energy Dashboard",
    page_icon="zap",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────
RESULTS_DIR = Path("results")
PRED_CSV    = RESULTS_DIR / "predictions.csv"
METRICS_CSV = RESULTS_DIR / "metrics.csv"

APPLIANCE_LABELS = {
    "fridge":          "Fridge",
    "kettle":          "Kettle",
    "microwave":       "Microwave",
    "washing_machine": "Washing Machine",
}

MODEL_NAMES = ["Random Forest", "XGBoost", "Comb. Optimization"]

TYPICAL_WATTS = {
    "fridge":          90,
    "kettle":          2335,
    "microwave":       588,
    "washing_machine": 400,
}

COLORS = {
    "fridge":          "#2196F3",
    "kettle":          "#FF5722",
    "microwave":       "#9C27B0",
    "washing_machine": "#4CAF50",
}


# ── Data loading (cached) ─────────────────────────────────────────────────
@st.cache_data
def load_predictions():
    if not PRED_CSV.exists():
        return None
    return pd.read_csv(PRED_CSV, parse_dates=["timestamp"], index_col="timestamp")


@st.cache_data
def load_metrics():
    if not METRICS_CSV.exists():
        return None
    return pd.read_csv(METRICS_CSV)


# ══════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════
st.title("NILM — Appliance-Level Energy Disaggregation")
st.markdown(
    "**Non-Intrusive Load Monitoring** estimates per-appliance electricity use "
    "from a single smart-meter reading.  \n"
    "Dataset: **REFIT House 2 (UK)**  |  "
    "Models: **Combinatorial Optimization, Random Forest, XGBoost**"
)
st.divider()

pred_df    = load_predictions()
metrics_df = load_metrics()

if pred_df is None or metrics_df is None:
    st.error(
        "Results not found. Please run `python train_and_evaluate.py` first "
        "to generate results/predictions.csv and results/metrics.csv."
    )
    st.stop()

# ══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("Controls")

    appliance_key = st.selectbox(
        "Appliance",
        options=list(APPLIANCE_LABELS.keys()),
        format_func=lambda k: APPLIANCE_LABELS[k],
    )

    model_name = st.selectbox("Model", options=MODEL_NAMES)

    st.subheader("Date range")
    min_d = pred_df.index.min().date()
    max_d = pred_df.index.max().date()
    date_range = st.date_input("Select", value=[min_d, max_d],
                               min_value=min_d, max_value=max_d)

    st.divider()
    st.markdown(
        "**Stack:** Python · scikit-learn · XGBoost · Streamlit · Plotly  \n"
        "**Data:** REFIT (CC BY 4.0)"
    )

# ── Filter by date range ──────────────────────────────────────────────────
if len(date_range) == 2:
    view = pred_df.loc[str(date_range[0]):str(date_range[1])]
else:
    view = pred_df

if view.empty:
    st.warning("No data for the selected date range.")
    st.stop()

# ══════════════════════════════════════════════════════════════════════════
# ROW 1: METRIC CARDS
# ══════════════════════════════════════════════════════════════════════════
st.subheader(
    f"Metrics — {APPLIANCE_LABELS[appliance_key]}  |  {model_name}"
)

mask = (
    (metrics_df["appliance"] == appliance_key) &
    (metrics_df["model"]     == model_name)
)
row = metrics_df[mask]

if not row.empty:
    r = row.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("F1-Score",     f"{r['f1']:.3f}",
              help="ON/OFF detection quality (1.0 = perfect)")
    c2.metric("MAE",          f"{r['mae']:.1f} W",
              help="Mean absolute power prediction error")
    c3.metric("Energy Error", f"{r['energy_error_pct']:.1f} %",
              help="Difference in total kWh over test period")
    c4.metric("Actual kWh",   f"{r['kwh_actual']:.3f} kWh",
              help="True energy used by this appliance in test period")
else:
    st.info("No metrics found for this combination.")

st.divider()

# ══════════════════════════════════════════════════════════════════════════
# ROW 2: POWER TIME-SERIES CHART
# ══════════════════════════════════════════════════════════════════════════
st.subheader("Power over Time")

pred_col   = f"{appliance_key}_{model_name}"
actual_col = f"{appliance_key}_actual"

if pred_col not in view.columns:
    st.warning(f"Column '{pred_col}' not found in predictions.csv.")
else:
    on_w       = TYPICAL_WATTS.get(appliance_key, 100)
    pred_watts = view[pred_col].fillna(0) * on_w

    fig = go.Figure()

    if "total" in view.columns:
        fig.add_scatter(x=view.index, y=view["total"],
                        name="Total Power",
                        line=dict(color="#BDBDBD", width=1), opacity=0.6)

    if actual_col in view.columns:
        fig.add_scatter(x=view.index, y=view[actual_col],
                        name=f"{APPLIANCE_LABELS[appliance_key]} (Actual)",
                        line=dict(color=COLORS[appliance_key], width=2))

    fig.add_scatter(x=view.index, y=pred_watts,
                    name=f"Predicted ({model_name})",
                    line=dict(color="#FF9800", width=2, dash="dash"))

    fig.update_layout(
        xaxis_title="Time", yaxis_title="Power (W)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1),
        height=400, margin=dict(l=0, r=0, t=10, b=0),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ══════════════════════════════════════════════════════════════════════════
# ROW 3: ON/OFF STATE DETAIL
# ══════════════════════════════════════════════════════════════════════════
st.subheader(f"ON/OFF State — {APPLIANCE_LABELS[appliance_key]}")

state_col      = f"{appliance_key}_state"
pred_state_col = f"{appliance_key}_{model_name}"

if state_col in view.columns and pred_state_col in view.columns:
    fig2 = go.Figure()
    fig2.add_scatter(x=view.index, y=view[state_col],
                     name="Actual State", fill="tozeroy",
                     line=dict(color=COLORS[appliance_key], width=1))
    fig2.add_scatter(x=view.index, y=view[pred_state_col].fillna(0),
                     name=f"Predicted ({model_name})", fill="tozeroy",
                     line=dict(color="#FF9800", width=1, dash="dash"),
                     opacity=0.6)
    fig2.update_layout(
        xaxis_title="Time",
        yaxis=dict(tickvals=[0, 1], ticktext=["OFF", "ON"]),
        height=220, margin=dict(l=0, r=0, t=10, b=0),
        hovermode="x unified",
    )
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ══════════════════════════════════════════════════════════════════════════
# ROW 4: RESULTS TABLE  +  ENERGY SHARE
# ══════════════════════════════════════════════════════════════════════════
col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("Full Results Table")
    disp = metrics_df.copy()
    disp.columns = [c.replace("_", " ").title() for c in disp.columns]
    disp["F1"]              = disp["F1"].map("{:.3f}".format)
    disp["Mae"]             = disp["Mae"].map("{:.1f} W".format)
    disp["Energy Error Pct"]= disp["Energy Error Pct"].map("{:.1f}%".format)
    disp["Kwh Actual"]      = disp["Kwh Actual"].map("{:.4f}".format)
    disp["Kwh Predicted"]   = disp["Kwh Predicted"].map("{:.4f}".format)
    st.dataframe(disp, use_container_width=True, hide_index=True)

with col_right:
    st.subheader("Energy Share (Actual)")
    energy_rows = []
    for app in APPLIANCE_LABELS:
        col = f"{app}_actual"
        if col in view.columns:
            kwh = view[col].sum() / 60 / 1000
            energy_rows.append({"Appliance": APPLIANCE_LABELS[app], "kWh": round(kwh, 4)})
    if energy_rows:
        edf = pd.DataFrame(energy_rows)
        fig3 = px.bar(edf, x="Appliance", y="kWh", color="Appliance",
                      color_discrete_sequence=list(COLORS.values()),
                      labels={"kWh": "Energy (kWh)"})
        fig3.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0),
                           showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

st.divider()

# ══════════════════════════════════════════════════════════════════════════
# ROW 5: MODEL COMPARISON (F1 per appliance)
# ══════════════════════════════════════════════════════════════════════════
st.subheader(f"Model Comparison — {APPLIANCE_LABELS[appliance_key]} (F1-Score)")
app_m = metrics_df[metrics_df["appliance"] == appliance_key].copy()
if not app_m.empty:
    fig4 = px.bar(app_m, x="model", y="f1", color="model",
                  text=app_m["f1"].map("{:.3f}".format),
                  color_discrete_sequence=["#2196F3", "#FF5722", "#9C27B0"],
                  labels={"f1": "F1-Score", "model": "Model"})
    fig4.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0),
                       yaxis_range=[0, 1], showlegend=False)
    st.plotly_chart(fig4, use_container_width=True)

st.caption(
    "NILM Project | REFIT Dataset (Murray et al., 2017) | CC BY 4.0 | "
    "Built with Streamlit"
)

