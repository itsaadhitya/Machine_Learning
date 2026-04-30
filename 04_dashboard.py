"""
FILE: 04_dashboard.py
PROJECT: Student Dropout Prediction — In-Database ML System
PURPOSE: Streamlit web dashboard that reads predictions and metrics
         from MySQL and presents them as interactive visualisations.

HOW STREAMLIT WORKS:
    Streamlit re-executes this entire script from top to bottom
    every time the user interacts with a widget. Expensive operations
    (like database queries) are wrapped with @st.cache_data so they
    run only once per cache period, not on every interaction.

LAUNCH:
    streamlit run 04_dashboard.py
    → opens automatically at http://localhost:8501

DEPENDENCIES:
    pip install streamlit plotly pandas mysql-connector-python
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import mysql.connector
from mysql.connector import Error

# st.set_page_config() MUST be the first Streamlit call in the script.
# Any Streamlit call before this raises a SetupError.
st.set_page_config(
    page_title="Student Dropout Analytics",
    page_icon="🎓",
    layout="wide",                    # Use the full browser width
    initial_sidebar_state="expanded",
)

DB_CONFIG = {
    "host":     "localhost",
    "user":     "root",
    "password": "11111",  # ← change this
    "database": "student_analytics"
}


# ---------------------------------------------------------------
# DATA LOADERS
# @st.cache_data(ttl=300) caches the return value for 300 seconds.
# Without this, every widget click would re-query MySQL, making
# the dashboard sluggish. The cache is keyed on the function
# arguments, so different filters can share the cached result.
# ---------------------------------------------------------------

@st.cache_data(ttl=300)
def load_predictions() -> pd.DataFrame:
    """
    Joins students, academic_performance, student_predictions,
    and outcome into one DataFrame for the dashboard to consume.
    Sorted by dropout_probability DESC so high-risk students
    appear first in tables without additional sorting in Python.
    """
    query = """
        SELECT
            s.student_id, s.name, s.age, s.department, s.enrolment_year,
            ap.attendance_rate, ap.assignment_score,
            ap.midterm_score,   ap.final_score,
            sp.dropout_probability, sp.dropout_predicted, sp.model_used,
            o.dropout AS actual_dropout
        FROM students s
            INNER JOIN academic_performance ap ON s.student_id = ap.student_id
            INNER JOIN student_predictions  sp ON s.student_id = sp.student_id
            INNER JOIN outcome              o  ON s.student_id = o.student_id
        ORDER BY sp.dropout_probability DESC
    """
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return pd.read_sql(query, conn)
    except Error as e:
        st.error(f"Database error: {e}")
        return pd.DataFrame()
    finally:
        if conn.is_connected():
            conn.close()


@st.cache_data(ttl=300)
def load_metrics() -> pd.DataFrame:
    """Retrieves stored evaluation metrics for all trained models."""
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return pd.read_sql(
            "SELECT model_name, accuracy, precision_score, recall_score, "
            "f1_score, roc_auc FROM model_evaluation ORDER BY evaluated_at DESC",
            conn
        )
    except Error as e:
        st.error(f"Database error: {e}")
        return pd.DataFrame()
    finally:
        if conn.is_connected():
            conn.close()


# ---------------------------------------------------------------
# LAYOUT
# ---------------------------------------------------------------

st.title("🎓 Student Dropout Prediction Dashboard")
st.markdown("Live predictions and model metrics from the MySQL database.")
st.divider()

df = load_predictions()
metrics = load_metrics()

if df.empty:
    st.warning("No prediction data found. Run 03_train_model.py first.")
    st.stop()   # Halt rendering — remaining code assumes df is populated


# ---------------------------------------------------------------
# SIDEBAR FILTERS
# st.sidebar widgets render in the side panel.
# Streamlit re-runs the script when any widget value changes,
# so df_filtered is automatically recomputed on each interaction.
# ---------------------------------------------------------------
st.sidebar.header("Filters")

# Show predictions from one model at a time (avoids duplicated rows)
selected_model = st.sidebar.selectbox(
    "Model", options=df["model_used"].unique().tolist()
)

# Multi-select: default = all departments selected
selected_depts = st.sidebar.multiselect(
    "Department",
    options=sorted(df["department"].unique().tolist()),
    default=sorted(df["department"].unique().tolist()),
)

# Probability threshold separating "high risk" from the rest
threshold = st.sidebar.slider(
    "High-Risk Threshold",
    min_value=0.0, max_value=1.0, value=0.70, step=0.05,
    format="%.0f%%",
    help="Students at or above this probability are flagged as high risk."
)

# Apply all three filters to produce the working DataFrame
df_f = df[
    (df["model_used"] == selected_model) &
    (df["department"].isin(selected_depts))
].copy()

# Derive a risk label for each student based on the threshold slider.
# pd.cut() is an alternative, but a lambda keeps the logic explicit.
df_f["risk_level"] = df_f["dropout_probability"].apply(
    lambda p: "High Risk" if p >= threshold
    else "Medium Risk" if p >= 0.40
    else "Low Risk"
)


# ---------------------------------------------------------------
# SECTION 1 — KPI CARDS
# st.metric() renders a prominent number with an optional delta.
# delta_color="inverse" colours an upward delta red (bad for risk).
# ---------------------------------------------------------------
st.subheader("Overview")
c1, c2, c3, c4 = st.columns(4)

total = len(df_f)
high_risk_n = (df_f["risk_level"] == "High Risk").sum()
avg_prob = df_f["dropout_probability"].mean()
actual_rate = df_f["actual_dropout"].mean()

c1.metric("Students",             f"{total:,}")
c2.metric("High-Risk Students",   f"{high_risk_n:,}",
          delta=f"{high_risk_n/total:.1%} of total",
          delta_color="inverse")
c3.metric("Avg Dropout Probability", f"{avg_prob:.1%}")
c4.metric("Actual Dropout Rate",     f"{actual_rate:.1%}")
st.divider()


# ---------------------------------------------------------------
# SECTION 2 — RISK DISTRIBUTION
# Two Plotly charts side by side using st.columns().
# Plotly charts are interactive (hover, zoom) unlike static
# matplotlib figures — more appropriate for a web dashboard.
# ---------------------------------------------------------------
st.subheader("Risk Distribution")
col_l, col_r = st.columns(2)

with col_l:
    # Histogram shows the spread of predicted probabilities.
    # add_vline marks the current threshold so the user can see
    # exactly how many students fall above the cut-off.
    fig_hist = px.histogram(
        df_f, x="dropout_probability", nbins=30,
        title="Distribution of Dropout Probability Scores",
        labels={"dropout_probability": "Dropout Probability"},
        color_discrete_sequence=["#3b82f6"],
    )
    fig_hist.add_vline(x=threshold, line_dash="dash", line_color="red",
                       annotation_text=f"Threshold ({threshold:.0%})")
    st.plotly_chart(fig_hist, use_container_width=True)

with col_r:
    # Donut chart (hole=0.4) summarises the three risk tiers.
    risk_counts = df_f["risk_level"].value_counts().reset_index()
    risk_counts.columns = ["Risk Level", "Count"]
    fig_pie = px.pie(
        risk_counts, names="Risk Level", values="Count",
        hole=0.4, title="Student Risk Level Breakdown",
        color="Risk Level",
        color_discrete_map={
            "High Risk":   "#ef4444",
            "Medium Risk": "#f59e0b",
            "Low Risk":    "#22c55e",
        },
    )
    st.plotly_chart(fig_pie, use_container_width=True)


# ---------------------------------------------------------------
# SECTION 3 — DEPARTMENT COMPARISON
# groupby + agg produces summary stats per department.
# Sorting by avg_risk descending highlights the highest-risk
# departments at the top of the bar chart naturally.
# ---------------------------------------------------------------
st.subheader("Department-Level Analysis")

dept_summary = (
    df_f.groupby("department")
    .agg(avg_risk=("dropout_probability", "mean"),
         total=("student_id", "count"))
    .reset_index()
    .sort_values("avg_risk", ascending=False)
)

fig_dept = px.bar(
    dept_summary, x="department", y="avg_risk",
    color="avg_risk", color_continuous_scale="RdYlGn_r",  # Red=high, Green=low
    title="Average Dropout Risk by Department",
    labels={"avg_risk": "Avg Dropout Probability", "department": "Department"},
    text=dept_summary["avg_risk"].apply(lambda v: f"{v:.1%}"),
)
fig_dept.update_traces(textposition="outside")
fig_dept.update_layout(showlegend=False, yaxis_tickformat=".0%")
st.plotly_chart(fig_dept, use_container_width=True)


# ---------------------------------------------------------------
# SECTION 4 — HIGH-RISK STUDENT TABLE
# st.dataframe() renders an interactive, sortable table.
# We select and rename columns before display for readability.
# ---------------------------------------------------------------
st.subheader(f"High-Risk Students  (probability ≥ {threshold:.0%})")

high_risk = df_f[df_f["risk_level"] == "High Risk"][[
    "name", "department", "age",
    "attendance_rate", "assignment_score",
    "dropout_probability", "actual_dropout",
]].copy()

# Format probability and actual outcome for human-readable display
high_risk["dropout_probability"] = high_risk["dropout_probability"].apply(
    lambda p: f"{p:.1%}"
)
high_risk["actual_dropout"] = high_risk["actual_dropout"].map(
    {0: "✅ No", 1: "❌ Yes"}
)
high_risk.columns = [
    "Name", "Department", "Age",
    "Attendance %", "Assignment Score",
    "Dropout Probability", "Actual Outcome",
]

st.dataframe(high_risk, use_container_width=True, hide_index=True)
st.caption(f"{len(high_risk)} high-risk students out of {total} total.")


# ---------------------------------------------------------------
# SECTION 5 — MODEL PERFORMANCE COMPARISON
# Metrics are reshaped from wide to long format using pd.melt()
# so Plotly can group bars by model with a single call.
#
# Wide format (one row per model):
#   model_name | accuracy | precision | recall | ...
# Long format (one row per metric):
#   model_name | metric_name | score
# ---------------------------------------------------------------
st.subheader("Model Performance Comparison")

if not metrics.empty:
    latest = metrics.groupby("model_name").first().reset_index()

    long = latest.melt(
        id_vars="model_name",
        value_vars=["accuracy", "precision_score",
                    "recall_score", "f1_score", "roc_auc"],
        var_name="Metric",
        value_name="Score",
    )

    fig_m = px.bar(
        long, x="Metric", y="Score", color="model_name",
        barmode="group",   # Side-by-side bars, one per model
        title="Model Evaluation Metrics (all values 0–1)",
        labels={"model_name": "Model"},
        range_y=[0, 1.05],
    )
    st.plotly_chart(fig_m, use_container_width=True)
    st.dataframe(latest.round(4), use_container_width=True, hide_index=True)
else:
    st.info("No metrics available — run 03_train_model.py first.")


# ---------------------------------------------------------------
# SECTION 6 — SCATTER PLOT
# Visualises the core relationship the model exploits:
# attendance ↓  →  dropout probability ↑
# Colour-coding by risk_level makes clusters instantly visible.
# ---------------------------------------------------------------
st.subheader("Attendance Rate vs Dropout Probability")

fig_sc = px.scatter(
    df_f, x="attendance_rate", y="dropout_probability",
    color="risk_level", opacity=0.6,
    color_discrete_map={
        "High Risk":   "#ef4444",
        "Medium Risk": "#f59e0b",
        "Low Risk":    "#22c55e",
    },
    title="Attendance Rate vs Predicted Dropout Probability",
    labels={
        "attendance_rate":    "Attendance Rate (%)",
        "dropout_probability": "Dropout Probability",
        "risk_level":         "Risk Level",
    },
)
st.plotly_chart(fig_sc, use_container_width=True)

st.divider()
st.caption("📘 University Project — Synthetic data, for educational purposes only.")
