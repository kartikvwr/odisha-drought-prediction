from __future__ import annotations

import io
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

from preprocessing import DISTRICTS, PROD, load_demo_monthly, predict_from_monthly

warnings.filterwarnings("ignore", category=UserWarning)

st.set_page_config(
    page_title="Odisha Drought Forecast",
    page_icon="🌾",
    layout="wide",
)

st.title("🌾 Odisha Drought Prediction System")
st.caption("Live deployment of the final trained machine-learning model")

with st.sidebar:
    st.header("Prediction Settings")
    district = st.selectbox("District", DISTRICTS)
    st.divider()
    st.info(
        "The model uses the latest 12 monthly observations. "
        "For the presentation, use the built-in demo data or upload a monthly engineered CSV."
    )

horizon = "SPEI12"
cfg = PROD[horizon]

st.subheader("Drought Prediction")

left, right = st.columns([1.1, 1])

with left:
    st.markdown("### 1. Choose input")
    demo = st.button("🚀 Use Built-in Demo Data", width="stretch")
    uploaded = st.file_uploader(
        "Or upload a monthly CSV/XLSX",
        type=["csv", "xlsx"],
        help="Best: one district's processed monthly file with a date column and the engineered climate features.",
    )

    st.caption("For a reliable live demonstration, click **Use Built-in Demo Data**.")

with right:
    st.markdown("### 2. Final model")
    st.metric("Production model", cfg["display_model"])
    st.write("Validation-selected production model")

source_df = None
source_name = None

if demo:
    source_df = load_demo_monthly(district)
    source_name = f"Built-in {district} monthly dataset"
elif uploaded is not None:
    try:
        if uploaded.name.lower().endswith(".csv"):
            source_df = pd.read_csv(uploaded)
        else:
            source_df = pd.read_excel(uploaded)
        source_name = uploaded.name
    except Exception as exc:
        st.error(f"Could not read the uploaded file: {exc}")

if source_df is not None:
    st.divider()
    st.markdown("### 3. Prediction")

    try:
        result = predict_from_monthly(source_df, district, horizon)

        c1, c2, c3 = st.columns(3)
        c1.metric("Drought Score", f"{result['prediction']:.3f}")
        c2.metric("Category", result["category"])
        c3.metric("Last month used", result["last_date"].strftime("%b %Y"))

        st.success(f"**{result['category']}** — severity level: **{result['severity']}**")

        st.markdown("### Model performance on untouched 2023–2025 test data")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("R²", f"{cfg['r2']:.3f}")
        m2.metric("RMSE", f"{cfg['rmse']:.3f}")
        m3.metric("MAE", f"{cfg['mae']:.3f}")
        m4.metric("Accuracy", f"{cfg['accuracy'] * 100:.2f}%")

        st.caption(
            f"Balanced accuracy: {cfg['balanced_accuracy'] * 100:.2f}% · "
            f"Macro F1: {cfg['f1_macro']:.3f}"
        )

        with st.expander("Show the latest 12-month input window"):
            display_df = source_df.copy()
            if "date" in display_df.columns:
                display_df["date"] = pd.to_datetime(display_df["date"], errors="coerce")
                display_df = display_df.sort_values("date").tail(12)
            st.dataframe(display_df, width="stretch")

        with st.expander("How the deployment works"):
            st.code(
                "12 months of climate features\n"
                "        ↓\n"
                "Saved StandardScaler\n"
                "        ↓\n"
                "District one-hot encoding\n"
                "        ↓\n"
                f"{cfg['display_model']}\n"
                "        ↓\n"
                "Saved target scaler inverse-transform\n"
                "        ↓\n"
                "Predicted drought severity",
                language="text",
            )

        st.caption(f"Input source: {source_name}")

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
else:
    st.markdown(
        """
        ### Presentation-ready demo

        Select a district, then click **Use Built-in Demo Data**.

        The app loads the **already-trained production model** — it does not retrain anything.
        """
    )

st.divider()
st.caption(
    "Research note: this deployment uses the end of the supplied 12-month climate sequence to generate the drought prediction; "
    "it should not be described as a next-month forecast unless the model is retrained for that target shift."
)
