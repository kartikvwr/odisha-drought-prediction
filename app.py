from __future__ import annotations

import warnings
import calendar
from datetime import date

import pandas as pd
import streamlit as st

from preprocessing import (
    DISTRICTS,
    MODEL_OPTIONS,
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
st.caption("Compare trained ML models using a current climate observation.")

with st.sidebar:
    st.header("Prediction Settings")
    district = st.selectbox("District", DISTRICTS)

    model_keys = list(MODEL_OPTIONS.keys())
    selected_model = st.selectbox(
        "Model",
        model_keys,
        format_func=lambda k: MODEL_OPTIONS[k]["label"],
        index=0,
        help="BiGRU is marked Preferred because it achieved the highest validation R².",
    )
    selected_cfg = MODEL_OPTIONS[selected_model]

    st.divider()
    if selected_cfg["preferred"]:
        st.success(
            "⭐ Preferred model: BiGRU\n\n"
            "Highest validation R² among the five evaluated RAW SPEI12 models."
        )
    else:
        st.info(
            "Alternative comparison model. "
            "BiGRU remains the preferred production model."
        )

st.subheader("Current Climate Observation")
st.caption(
    "Select the observation month and year and enter the six current climate values. "
    "The app combines them with historical district context to construct "
    "the 12-month temporal input required by the trained models."
)

BASE_INPUTS = ["rainfall", "pet", "rh", "solar", "wind", "soil_moisture"]

demo_df = load_demo_monthly(district).sort_values("date").copy()
history = demo_df[["date"] + BASE_INPUTS].tail(22).copy()
latest = history.tail(1).iloc[0]

st.markdown("### Observation month and year")
today = date.today()
month_col, year_col = st.columns(2)
with month_col:
    month = st.selectbox("Month", list(range(1, 13)), index=today.month - 1,
                         format_func=lambda m: calendar.month_name[m])
with year_col:
    year = st.selectbox("Year", list(range(2010, 2101)), index=today.year - 2010)
observation_date = date(int(year), month, 1)

left, right = st.columns(2)
with left:
    rainfall = st.number_input("Rainfall", value=float(latest["rainfall"]), format="%.4f")
    pet = st.number_input("PET", value=float(latest["pet"]), format="%.4f")
    rh = st.number_input("Relative Humidity", value=float(latest["rh"]), format="%.4f")
with right:
    solar = st.number_input("Solar Radiation", value=float(latest["solar"]), format="%.4f")
    wind = st.number_input("Wind Speed", value=float(latest["wind"]), format="%.4f")
    soil_moisture = st.number_input("Soil Moisture", value=float(latest["soil_moisture"]), format="%.4f")

st.markdown("---")

info_left, info_right = st.columns(2)
with info_left:
    st.markdown("### Selected model")
    if selected_cfg["preferred"]:
        st.success("⭐ BiGRU — Preferred")
    else:
        st.write(f"**{selected_model}**")
    st.caption(f"Validation R²: {selected_cfg['validation_r2']:.4f}")

with info_right:
    st.markdown("### Model comparison")
    comparison = pd.DataFrame(
        [
            {
                "Model": cfg["label"],
                "Validation R²": cfg["validation_r2"],
                "Preferred": "✓" if cfg["preferred"] else "",
            }
            for cfg in MODEL_OPTIONS.values()
        ]
    ).sort_values("Validation R²", ascending=False)
    st.dataframe(
        comparison,
        hide_index=True,
        width="stretch",
        column_config={
            "Validation R²": st.column_config.NumberColumn("Validation R²", format="%.4f")
        },
    )

run_prediction = st.button(
    f"🚀 Predict with {selected_model}",
    type="primary",
    width="stretch",
)

if run_prediction:
    try:
        selected_date = pd.Timestamp(observation_date)
        selected_month = selected_date.to_period("M").to_timestamp()

        # For a historical month already present in the district dataset, use the
        # actual preceding 22 months. Replace that month's six climate values with
        # the user's entered values. This makes historical testing legitimate.
        available_months = (
            demo_df["date"].dt.to_period("M").sort_values().unique()
        )
        selected_period = selected_month.to_period("M")

        if selected_period in available_months:
            prior = demo_df[
                demo_df["date"].dt.to_period("M") < selected_period
            ][["date"] + BASE_INPUTS].tail(22).copy()

            if len(prior) < 22:
                raise ValueError(
                    "Not enough historical context before the selected month. "
                    "Choose a later date in the available dataset."
                )

            current_row = pd.DataFrame(
                [{
                    "date": selected_month,
                    "rainfall": rainfall,
                    "pet": pet,
                    "rh": rh,
                    "solar": solar,
                    "wind": wind,
                    "soil_moisture": soil_moisture,
                }]
            )
            model_history = pd.concat(
                [prior, current_row],
                ignore_index=True,
            ).sort_values("date").reset_index(drop=True)

            context_note = (
                "Historical test mode: using the actual 22 months immediately "
                "preceding the selected month, with your entered values replacing "
                "the selected month's climate observation."
            )
        else:
            # For dates outside the stored dataset, use the latest available
            # historical context without relabeling those historical timestamps.
            # This is a scenario/nowcast mode, not a reconstruction of unseen history.
            historical_context = demo_df[["date"] + BASE_INPUTS].tail(22).copy()

            current_row = pd.DataFrame(
                [{
                    "date": selected_month,
                    "rainfall": rainfall,
                    "pet": pet,
                    "rh": rh,
                    "solar": solar,
                    "wind": wind,
                    "soil_moisture": soil_moisture,
                }]
            )

            model_history = pd.concat(
                [historical_context, current_row],
                ignore_index=True,
            ).sort_values("date").reset_index(drop=True)

            context_note = (
                "Scenario mode: the selected month is outside the stored dataset, "
                "so the model uses the latest 22 available historical observations "
                "as context and appends your entered observation."
            )

        result = predict_from_monthly(model_history, district, selected_model)

        st.success(
            f"Prediction generated for {selected_date.strftime('%B %Y')} using **{selected_model}**."
        )

        r1, r2, r3 = st.columns(3)
        r1.metric("Drought Score", f"{result['prediction']:.3f}")
        r2.metric("Drought Risk", result["category"])
        r3.metric("Severity", result["severity"])

        if selected_cfg["preferred"]:
            st.success(
                f"⭐ **Preferred model: BiGRU** — "
                f"{result['category']} ({result['severity']})"
            )
            st.caption(
                "BiGRU is preferred because it achieved the highest validation R² "
                "among the five evaluated RAW SPEI12 models."
            )
            st.caption(
                f"Final production BiGRU test R² on untouched 2023–2025 data: "
                f"{selected_cfg['final_test_r2']:.3f}"
            )
        else:
            st.info(
                f"**{selected_model}** predicts **{result['category']}** "
                f"with **{result['severity']}** severity. "
                "Compare against the preferred BiGRU for the production result."
            )

        with st.expander("Show the 12-month context used by the model"):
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
                "Saved feature scaling + district encoding\n"
                "        ↓\n"
                f"{selected_model}\n"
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
        2. Select the model.
        3. Select the observation month and year.
        4. Enter rainfall, PET, relative humidity, solar radiation, wind speed, and soil moisture.
        5. Click **Predict**.

        **⭐ BiGRU is the preferred production model.**
        Other models are provided for comparison and may produce different predictions.
        """
    )

st.divider()
st.caption(
    "Important: the trained models predict a drought score from a 12-month temporal input. "
    "The result is a predicted drought score/severity category, not a calibrated percentage probability. "
    "The model operates at monthly resolution."
)
