from __future__ import annotations

import warnings

import pandas as pd
import streamlit as st

from preprocessing import (
    DISTRICTS,
    PROD,
    load_demo_monthly,
    predict_from_monthly,
)

warnings.filterwarnings("ignore", category=UserWarning)

st.set_page_config(
    page_title="Odisha Drought Prediction",
    page_icon="🌾",
    layout="wide",
)

st.title("🌾 Odisha Drought Prediction System")
st.caption("Enter the latest 12 months of climate observations and run the trained ML model.")

# The final production model was trained on 12 monthly observations and uses district
# one-hot encoding internally. SPEI/model-selection terminology is intentionally hidden
# from the presentation UI.

with st.sidebar:
    st.header("Prediction Settings")
    district = st.selectbox("District", DISTRICTS)
    st.divider()
    st.info(
        "Enter the latest 12 monthly observations for rainfall, PET, relative humidity, "
        "solar radiation, wind speed, and soil moisture. The trained model converts these "
        "inputs into a drought score and severity category."
    )

cfg = PROD["SPEI12"]

# -------------------------------------------------------------------
# Build a 12-month manual-input template from the selected district.
# -------------------------------------------------------------------
demo_df = load_demo_monthly(district).sort_values("date").tail(12).copy()

INPUT_COLUMNS = [
    "date",
    "rainfall",
    "pet",
    "rh",
    "solar",
    "wind",
    "soil_moisture",
]

manual_template = demo_df[INPUT_COLUMNS].copy()

# Session state keeps the table stable while the user edits it.
if (
    "manual_input_df" not in st.session_state
    or st.session_state.get("manual_district") != district
):
    st.session_state["manual_input_df"] = manual_template
    st.session_state["manual_district"] = district

st.subheader("Enter Climate Data")

st.markdown(
    "### Latest 12 months"
)
st.caption(
    "One row = one month. Fill in the six climate variables below. "
    "The example values can be overwritten before prediction."
)

col1, col2 = st.columns([1, 1])
with col1:
    load_example = st.button("🔄 Load Example Data", width="stretch")
with col2:
    clear_values = st.button("🧹 Clear Values", width="stretch")

if load_example:
    st.session_state["manual_input_df"] = manual_template.copy()
    st.rerun()

if clear_values:
    cleared = manual_template.copy()
    for col in INPUT_COLUMNS[1:]:
        cleared[col] = None
    st.session_state["manual_input_df"] = cleared
    st.rerun()

edited_df = st.data_editor(
    st.session_state["manual_input_df"],
    hide_index=True,
    num_rows="fixed",
    width="stretch",
    column_config={
        "date": st.column_config.DateColumn("Month", disabled=True),
        "rainfall": st.column_config.NumberColumn("Rainfall"),
        "pet": st.column_config.NumberColumn("PET"),
        "rh": st.column_config.NumberColumn("Relative Humidity"),
        "solar": st.column_config.NumberColumn("Solar Radiation"),
        "wind": st.column_config.NumberColumn("Wind Speed"),
        "soil_moisture": st.column_config.NumberColumn("Soil Moisture"),
    },
    key="climate_input_table",
)

st.markdown("---")

c1, c2 = st.columns([1.2, 1])
with c1:
    st.markdown("### Machine-learning prediction")
    st.write(f"Production model: **{cfg['display_model']}**")
with c2:
    run_prediction = st.button("🚀 Predict Drought Risk", type="primary", width="stretch")

if run_prediction:
    try:
        prediction_df = edited_df.copy()

        # Ensure dates and numerical columns have the right types.
        prediction_df["date"] = pd.to_datetime(prediction_df["date"], errors="coerce")
        numeric_cols = INPUT_COLUMNS[1:]
        for col in numeric_cols:
            prediction_df[col] = pd.to_numeric(prediction_df[col], errors="coerce")

        missing = prediction_df[numeric_cols].isna().any()
        missing_cols = [col for col, is_missing in missing.items() if is_missing]

        if prediction_df["date"].isna().any():
            raise ValueError("Some month values are invalid.")
        if missing_cols:
            raise ValueError(
                "Please fill every cell for all 12 months. Missing values in: "
                + ", ".join(missing_cols)
            )

        result = predict_from_monthly(
            prediction_df[INPUT_COLUMNS],
            district,
            "SPEI12",
        )

        st.success("Prediction generated from the entered 12-month climate sequence.")

        r1, r2, r3 = st.columns(3)
        r1.metric("Drought Score", f"{result['prediction']:.3f}")
        r2.metric("Drought Risk", result["category"])
        r3.metric("Severity", result["severity"])

        st.markdown("### Result")
        st.info(
            f"**{result['category']}** with a **{result['severity']}** severity level."
        )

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

        with st.expander("How the ML pipeline works"):
            st.code(
                "12 months of climate observations\n"
                "        ↓\n"
                "Engineered climate features\n"
                "        ↓\n"
                "Saved feature scaler\n"
                "        ↓\n"
                "District encoding\n"
                "        ↓\n"
                "Trained BiGRU model\n"
                "        ↓\n"
                "Drought score\n"
                "        ↓\n"
                "Drought risk + severity",
                language="text",
            )

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

else:
    st.markdown(
        """
        ### How to use the application

        1. Select the district.
        2. Enter the latest 12 months of:
           - Rainfall
           - PET
           - Relative humidity
           - Solar radiation
           - Wind speed
           - Soil moisture
        3. Click **Predict Drought Risk**.

        The app uses the **already-trained production model**. It does not retrain anything.
        """
    )

st.divider()
st.caption(
    "Important: the current trained model uses a 12-month input sequence and predicts the "
    "drought condition represented by that sequence. It is not a calibrated probability model, "
    "so the result is reported as a drought risk/severity category rather than a percentage chance."
)
