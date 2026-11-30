from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import DISTRICTS, PROD, load_demo_monthly, predict_from_monthly

warnings.filterwarnings("ignore", category=UserWarning)

st.set_page_config(
    page_title="Odisha Drought Prediction",
    page_icon="🌾",
    layout="wide",
)

st.title("🌾 Odisha Drought Prediction System")
st.caption("Enter the current climate observation and run the already-trained ML model.")

with st.sidebar:
    st.header("Prediction Settings")
    district = st.selectbox("District", DISTRICTS)
    st.divider()
    st.info(
        "Enter the current observation for rainfall, PET, relative humidity, "
        "solar radiation, wind speed, and soil moisture. The app combines it "
        "with stored historical context to build the 12-month sequence required "
        "by the trained model."
    )

cfg = PROD["SPEI12"]

st.subheader("Current Climate Observation")
st.caption(
    "For the live demo, the six values below are treated as the current month's "
    "climate observation. The app uses stored district history as the remaining context."
)

# The deployed model needs 12 monthly rows plus enough warm-up history to calculate
# the 12-month rolling features. We therefore keep 22 historical rows and append
# the user's current observation as the 23rd row; the model then consumes the
# final 12 engineered rows.
BASE_INPUTS = [
    "rainfall",
    "pet",
    "rh",
    "solar",
    "wind",
    "soil_moisture",
]

demo_df = load_demo_monthly(district).sort_values("date").copy()
history = demo_df[["date"] + BASE_INPUTS].tail(22).copy()

latest = history.tail(1).iloc[0]

left, right = st.columns(2)

with left:
    rainfall = st.number_input(
        "Rainfall",
        value=float(latest["rainfall"]),
        format="%.4f",
        help="Current rainfall observation.",
    )
    pet = st.number_input(
        "PET",
        value=float(latest["pet"]),
        format="%.4f",
        help="Current potential evapotranspiration observation.",
    )
    rh = st.number_input(
        "Relative Humidity",
        value=float(latest["rh"]),
        format="%.4f",
        help="Current relative humidity observation.",
    )

with right:
    solar = st.number_input(
        "Solar Radiation",
        value=float(latest["solar"]),
        format="%.4f",
        help="Current solar radiation observation.",
    )
    wind = st.number_input(
        "Wind Speed",
        value=float(latest["wind"]),
        format="%.4f",
        help="Current wind speed observation.",
    )
    soil_moisture = st.number_input(
        "Soil Moisture",
        value=float(latest["soil_moisture"]),
        format="%.4f",
        help="Current soil-moisture observation.",
    )

st.markdown("---")

c1, c2 = st.columns([1.2, 1])
with c1:
    st.markdown("### Machine-learning prediction")
    st.write(f"Production model: **{cfg['display_model']}**")
with c2:
    run_prediction = st.button(
        "🚀 Predict Drought Risk",
        type="primary",
        width="stretch",
    )

if run_prediction:
    try:
        current_date = pd.Timestamp.today().to_period("M").to_timestamp()

        current_row = pd.DataFrame(
            [{
                "date": current_date,
                "rainfall": rainfall,
                "pet": pet,
                "rh": rh,
                "solar": solar,
                "wind": wind,
                "soil_moisture": soil_moisture,
            }]
        )

        model_history = pd.concat([history, current_row], ignore_index=True)

        result = predict_from_monthly(
            model_history,
            district,
            "SPEI12",
        )

        st.success("Prediction generated from the current observation and historical context.")

        r1, r2, r3 = st.columns(3)
        r1.metric("Drought Score", f"{result['prediction']:.3f}")
        r2.metric("Drought Risk", result["category"])
        r3.metric("Severity", result["severity"])

        st.info(
            f"**{result['category']}** with a **{result['severity']}** severity level."
        )

        st.caption(
            "The model uses the current observation together with historical district "
            "context to construct the required 12-month temporal input."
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

        with st.expander("Show the context used by the model"):
            display_df = model_history.tail(12).copy()
            display_df["date"] = pd.to_datetime(display_df["date"]).dt.strftime("%Y-%m")
            st.dataframe(display_df, hide_index=True, width="stretch")

        with st.expander("How the ML pipeline works"):
            st.code(
                "Current climate observation\n"
                "        +\n"
                "Historical district context\n"
                "        ↓\n"
                "12-month temporal sequence\n"
                "        ↓\n"
                "Engineered climate features\n"
                "        ↓\n"
                "Saved feature scaler\n"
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
        2. Enter the current values for:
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
    "Important: the model is a regression model trained on a 12-month temporal sequence. "
    "The displayed result is a predicted drought score and severity category, not a calibrated "
    "percentage probability of drought."
)
