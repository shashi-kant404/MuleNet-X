# app/main.py — MuleNet-X Streamlit Dashboard
# Run from the project root: streamlit run app/main.py

from datetime import date
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)

# -----------------------------------------------------------------------------
# Page configuration and paths
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="MuleNet-X | Financial Fraud Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
THRESHOLD = 0.8528  # selected using the validation set in Notebook 03

st.markdown(
    """
    <style>
      .main-title {
        font-size: 2.35rem;
        font-weight: 800;
        background: linear-gradient(90deg, #E94560, #2EC4B6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
      }
      .metric-card {
        background: #16213E;
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        border-left: 4px solid;
        margin-bottom: .5rem;
      }
      .risk-high { color: #E94560; font-size: 1.8rem; font-weight: 800; }
      .risk-medium { color: #D69E00; font-size: 1.8rem; font-weight: 800; }
      .risk-low { color: #4CAF50; font-size: 1.8rem; font-weight: 800; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Load trained artifacts. Isolation Forest is intentionally not loaded here.
# -----------------------------------------------------------------------------
@st.cache_resource
def load_models():
    required = {
        "XGBoost": MODELS_DIR / "xgboost_final.joblib",
        "Random Forest": MODELS_DIR / "random_forest.joblib",
        "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
        "Scaler": PROCESSED_DIR / "scaler.joblib",
        "Feature columns": PROCESSED_DIR / "feature_cols.json",
    }
    missing = [f"{name}: {path}" for name, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required model/data files are missing. Check these paths:\n- "
            + "\n- ".join(missing)
        )

    xgb_model = joblib.load(required["XGBoost"])
    # Force XGBoost inference to CPU
    xgb_model.set_params(
        device="cpu",
        n_jobs=4
    )

# Explicitly update the underlying Booster
    xgb_model.get_booster().set_param({
        "device": "cpu",
        "nthread": 4
    })
    rf_model = joblib.load(required["Random Forest"])
    lr_model = joblib.load(required["Logistic Regression"])
    scaler = joblib.load(required["Scaler"])
    with open(required["Feature columns"], "r", encoding="utf-8") as file:
        feature_cols = json.load(file)

    if not isinstance(feature_cols, list) or not feature_cols:
        raise ValueError("feature_cols.json must contain a non-empty JSON list.")

    expected = len(feature_cols)
    for name, model in [("XGBoost", xgb_model), ("Random Forest", rf_model),
                        ("Logistic Regression", lr_model)]:
        model_features = getattr(model, "n_features_in_", expected)
        if model_features != expected:
            raise ValueError(
                f"{name} expects {model_features} features, but feature_cols.json "
                f"contains {expected}. Recheck that the model and feature file "
                "come from the same training run."
            )

    return xgb_model, rf_model, lr_model, scaler, feature_cols


@st.cache_resource(show_spinner="Loading saved validation and test arrays...")
def load_evaluation_data():
    required_files = [
        "X_val.npy", "y_val.npy", "X_test.npy", "y_test.npy",
    ]
    missing = [name for name in required_files if not (PROCESSED_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing evaluation arrays in data/processed/: " + ", ".join(missing)
        )

    X_val = np.load(PROCESSED_DIR / "X_val.npy", mmap_mode="r")
    y_val = np.load(PROCESSED_DIR / "y_val.npy", mmap_mode="r")
    X_test = np.load(PROCESSED_DIR / "X_test.npy", mmap_mode="r")
    y_test = np.load(PROCESSED_DIR / "y_test.npy", mmap_mode="r")

    probability_path = PROCESSED_DIR / "xgb_test_proba.npy"
    if probability_path.exists():
        xgb_test_proba = np.load(probability_path)
    else:
        xgb_test_proba = None

    return X_val, y_val, X_test, y_test, xgb_test_proba


@st.cache_data(show_spinner="Generating XGBoost test predictions (first run only)...")
def generate_xgb_test_probabilities():
    """Cache test predictions so page navigation does not rerun inference."""
    model = load_models()[0]
    X_test_local = load_evaluation_data()[2]
    return np.asarray(model.predict_proba(X_test_local)[:, 1], dtype=np.float32)


@st.cache_data(show_spinner="Generating validation predictions (first run only)...")
def generate_validation_probabilities():
    """Calculate validation probabilities once and reuse them across reruns."""
    xgb_local, rf_local, lr_local, _, _ = load_models()
    X_val_local = load_evaluation_data()[0]
    lr_probability = np.asarray(lr_local.predict_proba(X_val_local)[:, 1], dtype=np.float32)
    rf_probability = np.asarray(rf_local.predict_proba(X_val_local)[:, 1], dtype=np.float32)
    xgb_probability = np.asarray(xgb_local.predict_proba(X_val_local)[:, 1], dtype=np.float32)
    return lr_probability, rf_probability, xgb_probability


try:
    xgb_model, rf_model, lr_model, scaler, FEATURE_COLS = load_models()
    X_val, y_val, X_test, y_test, xgb_test_proba = load_evaluation_data()
except Exception as exc:
    st.error(f"Unable to initialise MuleNet-X: {exc}")
    st.info(
        "Expected project structure: models/*.joblib and "
        "data/processed/{scaler.joblib, feature_cols.json, X_val.npy, "
        "y_val.npy, X_test.npy, y_test.npy}."
    )
    st.stop()

# Check the saved arrays and model inputs are compatible.
if X_val.ndim != 2 or X_test.ndim != 2:
    st.error("X_val.npy and X_test.npy must be two-dimensional feature matrices.")
    st.stop()
if X_val.shape[1] != len(FEATURE_COLS) or X_test.shape[1] != len(FEATURE_COLS):
    st.error(
        "Feature-count mismatch: saved arrays and feature_cols.json do not match. "
        "Regenerate the preprocessing artifacts and retrain the models together."
    )
    st.stop()
if len(y_val) != len(X_val) or len(y_test) != len(X_test):
    st.error("Feature and label array lengths do not match.")
    st.stop()

if xgb_test_proba is None:
    xgb_test_proba = generate_xgb_test_probabilities()
if len(xgb_test_proba) != len(y_test):
    st.error("xgb_test_proba.npy length does not match y_test.npy.")
    st.stop()


# -----------------------------------------------------------------------------
# Helper functions for the Risk Predictor
# -----------------------------------------------------------------------------
def account_feature_values(
    tx_sent, unique_receivers, total_sent, mean_sent, median_sent, std_sent,
    max_sent, unique_pay_currencies, unique_pay_formats, self_transfers,
    tx_received, total_received, mean_received, median_received, std_received,
    max_received, unique_senders, unique_recv_currencies,
):
    """Build the account aggregate names used in Notebook 02."""
    values = {
        "n_tx_sent": float(tx_sent),
        "total_amount_sent": float(total_sent),
        "mean_amount_sent": float(mean_sent),
        "median_amount_sent": float(median_sent),
        "std_amount_sent": float(std_sent),
        "max_amount_sent": float(max_sent),
        "n_unique_receivers": float(unique_receivers),
        "n_unique_pay_currencies": float(unique_pay_currencies),
        "n_unique_pay_formats": float(unique_pay_formats),
        "n_self_transfers": float(self_transfers),
        "n_tx_received": float(tx_received),
        "total_amount_received": float(total_received),
        "mean_amount_received": float(mean_received),
        "median_amount_received": float(median_received),
        "std_amount_received": float(std_received),
        "max_amount_received": float(max_received),
        "n_unique_senders": float(unique_senders),
        "n_unique_recv_currencies": float(unique_recv_currencies),
    }
    values["fan_out_ratio"] = values["n_unique_receivers"] / max(values["n_tx_sent"], 1.0)
    values["fan_in_ratio"] = values["n_unique_senders"] / max(values["n_tx_received"], 1.0)
    values["send_receive_amount_ratio"] = values["total_amount_sent"] / max(values["total_amount_received"], 0.01)
    values["send_receive_count_ratio"] = values["n_tx_sent"] / max(values["n_tx_received"], 1.0)
    values["currency_diversity"] = values["n_unique_pay_currencies"] + values["n_unique_recv_currencies"]

    for col in [
        "total_amount_sent", "mean_amount_sent", "median_amount_sent", "max_amount_sent",
        "total_amount_received", "mean_amount_received", "median_amount_received",
        "max_amount_received",
    ]:
        values[f"log_{col}"] = float(np.log1p(max(values[col], 0.0)))
    return values


def make_manual_feature_vector(form_values):
    """Create a best-effort vector in the exact saved feature-column order.

    The interactive form cannot recreate all historical account features. Any
    feature not supplied by the form remains zero, so this is a demonstration
    prototype, not a fully faithful production inference pipeline.
    """
    feature_map = {name: 0.0 for name in FEATURE_COLS}
    for key, value in form_values.items():
        if key in feature_map:
            feature_map[key] = float(value)

    # Dynamically set one-hot columns using the suffix used by get_dummies.
    for column in FEATURE_COLS:
        if column.startswith("Payment Format_"):
            feature_map[column] = float(column == f"Payment Format_{form_values['payment_format']}")
        elif column.startswith("Receiving Currency_"):
            feature_map[column] = float(column == f"Receiving Currency_{form_values['receiving_currency']}")
        elif column.startswith("Payment Currency_"):
            feature_map[column] = float(column == f"Payment Currency_{form_values['payment_currency']}")

    raw = np.asarray([feature_map[name] for name in FEATURE_COLS], dtype=np.float32).reshape(1, -1)
    return raw



# -----------------------------------------------------------------------------
# Sidebar navigation
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔍 MuleNet-X")
    st.markdown("*Financial Fraud Detection*")
    st.divider()
    page = st.radio(
        "Navigate",
        ["📊 Overview", "⚠️ Risk Predictor", "📈 Model Evaluation", "🧠 SHAP Insights"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Dataset:** IBM AML HI-Small")
    st.markdown("**Best Model:** XGBoost")
    st.markdown("**Test PR-AUC:** `0.7021` (reported project result)")
    st.markdown("**IIIT-Raichur | AD24B1057**")


# -----------------------------------------------------------------------------
# Page 1 — Overview
# -----------------------------------------------------------------------------
if page == "📊 Overview":
    st.markdown('<p class="main-title">MuleNet-X Dashboard</p>', unsafe_allow_html=True)
    st.markdown("**AI-Powered Financial Mule Account & Fraud Network Detection**")
    st.divider()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Transactions", "5,078,345", "HI-Small Dataset")
    k2.metric("Laundering Labels", "5,177", "0.102% of dataset")
    k3.metric("Test PR-AUC", "0.7021", "Primary metric")
    k4.metric("Test Precision", "86.57%")
    k5.metric("Test Recall", "59.22%")
    st.divider()

    left, right = st.columns([1, 2])
    with left:
        st.markdown("### Class Distribution")
        pie = go.Figure(
            go.Pie(
                labels=["Normal", "Laundering"],
                values=[5_073_168, 5_177],
                hole=0.55,
                marker_colors=["#2EC4B6", "#E94560"],
                textinfo="label+percent",
            )
        )
        pie.update_layout(height=340, margin=dict(t=15, b=10, l=5, r=5),
                          showlegend=False)
        st.plotly_chart(pie, width="stretch")
        st.caption("Approximate class ratio: 1 laundering transaction per 980 normal transactions.")

    with right:
        st.markdown("### EDA Key Findings")
        findings = [
            ("🔴 ACH Format", "0.75% laundering rate; approximately 7.4× the dataset average. ACH contains 86.6% of labelled laundering transactions."),
            ("🟡 Transaction Amount", "Strong right-skew in transaction amounts; log transformation was applied to amount features."),
            ("🟢 Temporal Behaviour", "Laundering activity is concentrated during daytime hours. Midnight reinvestment activity was observed as normal in this dataset."),
            ("🔵 Account Network", "Fan-out, fan-in, and account activity features represent sender/receiver behaviour."),
        ]
        for heading, description in findings:
            st.markdown(f"**{heading}**")
            st.caption(description)
            st.divider()

    st.markdown("### Model Performance Progression — Validation PR-AUC")
    progress = pd.DataFrame({
        "Model": ["Random baseline", "Logistic Regression", "Random Forest", "XGBoost (Final)"],
        "PR-AUC": [float(np.mean(y_val)), 0.0860, 0.3149, 0.5914],
    })
    bar = px.bar(progress, x="PR-AUC", y="Model", orientation="h", text="PR-AUC")
    bar.update_traces(texttemplate="%{x:.3f}", textposition="outside")
    bar.update_layout(height=300, xaxis_range=[0, 0.75])
    st.plotly_chart(bar, width="stretch")

    st.info(
        "Imbalance handling: class weighting was used during supervised training. "
        "The original dataset was not converted to a 50:50 class distribution using SMOTE or undersampling."
    )


# -----------------------------------------------------------------------------
# Page 2 — Risk Predictor
# -----------------------------------------------------------------------------
elif page == "⚠️ Risk Predictor":
    st.markdown('<p class="main-title">Transaction Risk Predictor</p>', unsafe_allow_html=True)
    st.markdown("Assess a held-out transaction or try the simplified manual-input prototype.")
    st.divider()

    tab_test, tab_manual = st.tabs(["Use a real held-out test transaction", "Manual input prototype"])

    with tab_test:
        st.markdown("### Prediction using the saved test feature matrix")
        st.caption("This uses the complete, already-preprocessed feature vector from X_test.npy.")
        positive_indices = np.flatnonzero(y_test == 1)
        negative_indices = np.flatnonzero(y_test == 0)
        sample_type = st.radio("Choose sample class for demonstration", ["Laundering example", "Normal example"], horizontal=True)
        candidates = positive_indices if sample_type == "Laundering example" else negative_indices
        if len(candidates) == 0:
            st.warning("No examples of this class were found in y_test.npy.")
        else:
            # Show a manageable sample list; the first 1000 matching rows are enough for a demo.
            candidates = candidates[: min(1000, len(candidates))]
            selected_index = st.selectbox("Test-row index", candidates.tolist(), index=0)
            if st.button("Analyse held-out transaction", type="primary", key="analyse_test_row"):
                probability = float(xgb_test_proba[int(selected_index)])
                predicted = int(probability >= THRESHOLD)
                actual = int(y_test[int(selected_index)])
                risk_name = "HIGH RISK" if predicted else "LOW RISK"
                st.metric("Predicted laundering probability", f"{probability:.4%}")
                st.metric("Prediction at threshold 0.8528", risk_name)
                st.write(f"Actual held-out label: **{'Laundering (1)' if actual else 'Normal (0)'}**")
                st.caption("This example uses the complete 96-feature test row (or the exact feature count saved by your notebook), not manually fabricated missing features.")

    with tab_manual:
        st.warning(
            "Demonstration limitation: the manual form cannot collect every historical account feature. "
            "Unprovided columns are set to zero. Treat this as a simplified prototype, not a production-grade risk score. "
            "For the most defensible live demo, use the held-out test transaction tab."
        )
        left, right = st.columns(2)
        with left:
            st.markdown("### Transaction Details")
            amount_received = st.number_input("Amount Received", min_value=0.0, value=5000.0, step=100.0)
            amount_paid = st.number_input("Amount Paid", min_value=0.0, value=5000.0, step=100.0)
            payment_format = st.selectbox("Payment Format", ["ACH", "Cheque", "Credit Card", "Wire", "Cash", "Reinvestment", "Bitcoin"])
            receiving_currency = st.selectbox("Receiving Currency", ["USD", "EUR", "GBP", "INR", "Bitcoin"], index=0)
            payment_currency = st.selectbox("Payment Currency", ["USD", "EUR", "GBP", "INR", "Bitcoin"], index=0)
            transaction_date = st.date_input("Transaction Date", value=date(2022, 9, 5))
            tx_hour = st.slider("Transaction Hour", 0, 23, 14)
            is_self = st.checkbox("Self-transfer / reinvestment", value=False)

            st.markdown("### Sender Account Profile")
            s_tx_sent = st.number_input("Sender transactions sent", min_value=0, value=50)
            s_unique_receivers = st.number_input("Sender unique receivers", min_value=0, value=15)
            s_total_sent = st.number_input("Sender total amount sent", min_value=0.0, value=250000.0)
            s_tx_received = st.number_input("Sender transactions received", min_value=0, value=5)
            s_total_received = st.number_input("Sender total amount received", min_value=0.0, value=20000.0)
            s_unique_senders = st.number_input("Sender unique senders", min_value=0, value=3)

        with right:
            st.markdown("### Receiver Account Profile")
            r_tx_sent = st.number_input("Receiver transactions sent", min_value=0, value=20)
            r_unique_receivers = st.number_input("Receiver unique receivers", min_value=0, value=8)
            r_total_sent = st.number_input("Receiver total amount sent", min_value=0.0, value=80000.0)
            r_tx_received = st.number_input("Receiver transactions received", min_value=0, value=30)
            r_total_received = st.number_input("Receiver total amount received", min_value=0.0, value=120000.0)
            r_unique_senders = st.number_input("Receiver unique senders", min_value=0, value=12)
            st.markdown("### Analyse")
            st.caption("Other account statistics are approximated using the supplied totals and counts.")

            if st.button("Analyse manual transaction", type="primary", width="stretch"):
                sender_values = account_feature_values(
                    s_tx_sent, s_unique_receivers, s_total_sent,
                    s_total_sent / max(s_tx_sent, 1), s_total_sent / max(s_tx_sent, 1), 0.0,
                    s_total_sent / max(s_tx_sent, 1), 1, 1, int(is_self),
                    s_tx_received, s_total_received,
                    s_total_received / max(s_tx_received, 1),
                    s_total_received / max(s_tx_received, 1), 0.0,
                    s_total_received / max(s_tx_received, 1), s_unique_senders, 1,
                )
                receiver_values = account_feature_values(
                    r_tx_sent, r_unique_receivers, r_total_sent,
                    r_total_sent / max(r_tx_sent, 1), r_total_sent / max(r_tx_sent, 1), 0.0,
                    r_total_sent / max(r_tx_sent, 1), 1, 1, 0,
                    r_tx_received, r_total_received,
                    r_total_received / max(r_tx_received, 1),
                    r_total_received / max(r_tx_received, 1), 0.0,
                    r_total_received / max(r_tx_received, 1), r_unique_senders, 1,
                )

                dow = transaction_date.weekday()
                # Notebook 02 uses a median inter-transaction gap of 960 seconds.
                gap_seconds = 960.0
                form_values = {
                    "payment_format": payment_format,
                    "receiving_currency": receiving_currency,
                    "payment_currency": payment_currency,
                    "tx_hour": tx_hour,
                    "tx_day_of_week": dow,
                    "tx_day": transaction_date.day,
                    "is_business_hours": int(8 <= tx_hour <= 18),
                    "is_weekend": int(dow >= 5),
                    "is_midnight_batch": int(tx_hour == 0 and payment_format == "Reinvestment"),
                    "seconds_since_last_tx_sender": gap_seconds,
                    "log_seconds_since_last_tx": np.log1p(gap_seconds),
                    "log_amount_received": np.log1p(amount_received),
                    "log_amount_paid": np.log1p(amount_paid),
                    "amount_ratio": amount_received / max(amount_paid, 0.01),
                    "is_self_transfer": int(is_self),
                }
                for key, value in sender_values.items():
                    form_values[f"s_{key}"] = value
                for key, value in receiver_values.items():
                    form_values[f"r_{key}"] = value

                raw_vector = make_manual_feature_vector(form_values)
                scaled_vector = scaler.transform(raw_vector)
                probability = float(xgb_model.predict_proba(scaled_vector)[0, 1])

                if probability >= THRESHOLD:
                    risk_label, risk_class, risk_color, emoji = "HIGH RISK", "risk-high", "#E94560", "🚨"
                elif probability >= 0.30:
                    risk_label, risk_class, risk_color, emoji = "MEDIUM RISK", "risk-medium", "#D69E00", "⚠️"
                else:
                    risk_label, risk_class, risk_color, emoji = "LOW RISK", "risk-low", "#4CAF50", "✅"

                st.markdown(
                    f'<div class="metric-card" style="border-color:{risk_color}">'
                    f'<div style="color:{risk_color};font-weight:600">{emoji} RISK LEVEL</div>'
                    f'<div class="{risk_class}">{risk_label}</div>'
                    f'<div style="color:#dddddd">Model probability: <b>{probability:.4f}</b> | threshold: {THRESHOLD:.4f}</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number", value=probability * 100,
                    number={"suffix": "%"},
                    gauge={"axis": {"range": [0, 100]}, "bar": {"color": risk_color},
                           "steps": [{"range": [0, 30]}, {"range": [30, 85]}, {"range": [85, 100]}],
                           "threshold": {"line": {"color": "red", "width": 3}, "value": THRESHOLD * 100}},
                    title={"text": "Predicted laundering probability"},
                ))
                gauge.update_layout(height=280, margin=dict(t=40, b=10))
                st.plotly_chart(gauge, width="stretch")
                st.caption("Manual-input result is illustrative because some training features are unavailable from this form.")


# -----------------------------------------------------------------------------
# Page 3 — Model Evaluation
# -----------------------------------------------------------------------------
elif page == "📈 Model Evaluation":
    st.markdown('<p class="main-title">Model Evaluation</p>', unsafe_allow_html=True)
    st.markdown("### Validation Set Comparison")

    results = pd.DataFrame([
        {"Model": "Logistic Regression", "Type": "Supervised baseline", "PR-AUC": 0.0860,
         "F1": 0.2041, "Precision": 0.2754, "Recall": 0.1622, "Threshold": 0.9903},
        {"Model": "Random Forest", "Type": "Ensemble", "PR-AUC": 0.3149,
         "F1": 0.3686, "Precision": 0.3315, "Recall": 0.4151, "Threshold": 0.7821},
        {"Model": "XGBoost (Final)", "Type": "Best model", "PR-AUC": 0.5914,
         "F1": 0.6270, "Precision": 0.8603, "Recall": 0.4932, "Threshold": THRESHOLD},
    ])
    st.dataframe(
        results.style.highlight_max(subset=["PR-AUC", "F1", "Precision", "Recall"], color="#1a3a1a")
        .format({"PR-AUC": "{:.4f}", "F1": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "Threshold": "{:.4f}"}),
        width="stretch",
        hide_index=True,
    )
    st.caption("Isolation Forest is retained as a separate notebook experiment and is not part of this supervised-model comparison.")
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Precision–Recall Curves (Validation)")
        fig_pr = go.Figure()
        lr_val_probability, rf_val_probability, xgb_val_probability = generate_validation_probabilities()
        for name, probabilities, color in [
            ("Logistic Regression", lr_val_probability, "#2196F3"),
            ("Random Forest", rf_val_probability, "#FF9800"),
            ("XGBoost", xgb_val_probability, "#E94560"),
        ]:
            precision, recall, _ = precision_recall_curve(y_val, probabilities)
            ap = average_precision_score(y_val, probabilities)
            fig_pr.add_trace(go.Scatter(
                x=recall, y=precision, mode="lines", name=f"{name} (AP={ap:.3f})",
                line=dict(color=color, width=2.3),
            ))
        baseline = float(np.mean(y_val))
        fig_pr.add_hline(y=baseline, line_dash="dash", line_color="gray",
                         annotation_text=f"Random baseline ({baseline:.4f})")
        fig_pr.update_layout(
            xaxis_title="Recall", yaxis_title="Precision", xaxis_range=[0, 1], yaxis_range=[0, 1],
            height=400, margin=dict(t=15, b=15),
        )
        st.plotly_chart(fig_pr, width="stretch")

    with col2:
        st.markdown("### Test Confusion Matrix — XGBoost")
        predictions = (xgb_test_proba >= THRESHOLD).astype(int)
        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
        fig_cm = px.imshow(
            cm, text_auto=True, aspect="auto",
            x=["Normal", "Laundering"], y=["Normal", "Laundering"],
            labels={"x": "Predicted", "y": "Actual", "color": "Transactions"},
            color_continuous_scale="Blues",
        )
        fig_cm.update_layout(height=400, margin=dict(t=15, b=15), coloraxis_showscale=False)
        st.plotly_chart(fig_cm, width="stretch")
        tn, fp, fn, tp = cm.ravel()
        st.markdown(
            f"- **True positives:** {tp:,}\n"
            f"- **False negatives:** {fn:,}\n"
            f"- **False positives:** {fp:,}\n"
            f"- **True negatives:** {tn:,}"
        )

    st.divider()
    st.markdown("### Final Test Set Results — XGBoost")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("PR-AUC", f"{average_precision_score(y_test, xgb_test_proba):.4f}")
    c2.metric("F1-score", "0.7033", "reported notebook result")
    c3.metric("Precision", "86.57%", "reported notebook result")
    c4.metric("Recall", "59.22%", "reported notebook result")
    c5.metric("False alarms", f"{fp:,}", "calculated from saved test predictions")
    st.caption("The test PR-AUC above is calculated from the saved test labels and probabilities. Other displayed metrics are the reported final notebook results.")


# -----------------------------------------------------------------------------
# Page 4 — SHAP Insights
# -----------------------------------------------------------------------------
elif page == "🧠 SHAP Insights":
    st.markdown('<p class="main-title">SHAP Explainability</p>', unsafe_allow_html=True)
    st.markdown("SHAP (SHapley Additive exPlanations) describes feature contributions to model predictions.")
    st.divider()

    shap_data = pd.DataFrame({
        "Feature": [
            "Payment Format_ACH", "s_n_unique_receivers", "s_fan_out_ratio",
            "r_fan_in_ratio", "seconds_since_last_tx_sender", "log_amount_received",
            "s_n_tx_sent", "Payment Format_Cheque", "Payment Format_Credit Card",
            "s_n_unique_pay_currencies", "log_amount_paid", "is_self_transfer",
            "s_n_tx_received", "s_currency_diversity", "tx_day",
        ],
        "Mean absolute SHAP": [
            0.5810, 0.1759, 0.1529, 0.1196, 0.0897, 0.0684, 0.0683,
            0.0441, 0.0395, 0.0315, 0.0287, 0.0265, 0.0241, 0.0198, 0.0176,
        ],
    })
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("### Top Features by Mean |SHAP|")
        fig_shap = px.bar(
            shap_data.sort_values("Mean absolute SHAP"),
            x="Mean absolute SHAP", y="Feature", orientation="h",
            text="Mean absolute SHAP",
        )
        fig_shap.update_traces(texttemplate="%{x:.4f}", textposition="outside")
        fig_shap.update_layout(height=570, margin=dict(t=10, b=10, r=80))
        st.plotly_chart(fig_shap, width="stretch")
    with right:
        st.markdown("### Feature Interpretation")
        explanations = [
            ("Payment Format — ACH", "Dominant feature in this trained model. The dataset contains a strong association between ACH and labelled laundering transactions."),
            ("Sender unique receivers", "Counts distinct receiver accounts associated with a sender; related to fan-out behaviour."),
            ("Sender fan-out ratio", "Unique receivers divided by the sender's transaction count."),
            ("Receiver fan-in ratio", "Unique senders divided by the receiver's transaction count."),
            ("Transaction velocity", "Time since the sender's previous transaction."),
            ("Log transaction amount", "Represents transaction size after reducing the effect of extreme right-skew."),
        ]
        for title, description in explanations:
            with st.expander(title):
                st.write(description)

    st.divider()
    st.info(
        "Interpretation note: the chart shows mean absolute SHAP importance, which measures the magnitude "
        "of feature contribution, not whether a feature always increases or decreases risk. "
        "ACH dominance is a limitation of this synthetic dataset and may not generalise to real banking data."
    )
