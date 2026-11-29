from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import re
import warnings

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "processed"

DISTRICTS = ["Balangir", "Bargarh", "Nuapada", "Kalahandi", "Sundargarh"]
LOOKBACK = 12

RAW_NUMERIC_FEATURES = [
    "rainfall", "pet", "rh", "solar", "wind", "soil_moisture",
    "water_balance", "month_sin", "month_cos",
    "rainfall_3m_sum", "pet_3m_sum", "wb_3m_sum",
    "rainfall_6m_sum", "pet_6m_sum", "wb_6m_sum",
    "rainfall_12m_sum", "pet_12m_sum", "wb_12m_sum",
    "soil_3m_mean", "rh_3m_mean", "soil_6m_mean", "rh_6m_mean",
    "soil_12m_mean", "rh_12m_mean",
]

PROD = {
    "SPEI1": {
        "model_file": "FINAL__SPEI1__LASSO__BiGRU.keras",
        "scaler_file": "FINAL__SPEI1__LASSO__BiGRU__target_scaler.joblib",
        "features_file": "FINAL__SPEI1__LASSO__BiGRU__features.txt",
        "model_type": "neural",
        "display_model": "BiGRU (LASSO)",
        "r2": -0.143709,
        "rmse": 0.998657,
        "mae": 0.831447,
        "accuracy": 0.9278,
        "balanced_accuracy": 0.2500,
        "f1_macro": 0.1925,
    },
    "SPEI3": {
        "model_file": "FINAL__SPEI3__RAW__XGBoost.joblib",
        "scaler_file": "FINAL__SPEI3__RAW__XGBoost__target_scaler.joblib",
        "features_file": "FINAL__SPEI3__RAW__XGBoost__features.txt",
        "model_type": "xgb",
        "display_model": "XGBoost (RAW)",
        "r2": 0.300378,
        "rmse": 0.771933,
        "mae": 0.583883,
        "accuracy": 0.9500,
        "balanced_accuracy": 0.3731,
        "f1_macro": 0.2348,
    },
    "SPEI6": {
        "model_file": "FINAL__SPEI6__RAW__BiGRU.keras",
        "scaler_file": "FINAL__SPEI6__RAW__BiGRU__target_scaler.joblib",
        "features_file": "FINAL__SPEI6__RAW__BiGRU__features.txt",
        "model_type": "neural",
        "display_model": "BiGRU (RAW)",
        "r2": 0.294192,
        "rmse": 0.783996,
        "mae": 0.606178,
        "accuracy": 0.9722,
        "balanced_accuracy": 0.3314,
        "f1_macro": 0.1972,
    },
    "SPEI12": {
        "model_file": "FINAL__SPEI12__RAW__BiGRU.keras",
        "scaler_file": "FINAL__SPEI12__RAW__BiGRU__target_scaler.joblib",
        "features_file": "FINAL__SPEI12__RAW__BiGRU__features.txt",
        "model_type": "neural",
        "display_model": "BiGRU (RAW)",
        "r2": 0.787271,
        "rmse": 0.430318,
        "mae": 0.327350,
        "accuracy": 0.9611,
        "balanced_accuracy": 0.5146,
        "f1_macro": 0.3141,
    },
}


# Cacheable artifacts are loaded once per Streamlit process.
def _load_feature_spec(path: Path) -> tuple[list[str], list[str]]:
    text = path.read_text(encoding="utf-8")
    numeric_block = re.search(r"numeric_features:\n(.*?)(?:district_features:|$)", text, re.S)
    district_block = re.search(r"district_features:\n(.*)$", text, re.S)
    if not numeric_block or not district_block:
        raise ValueError(f"Could not parse feature specification: {path}")
    numeric = [x.strip() for x in numeric_block.group(1).splitlines() if x.strip()]
    district = [x.strip() for x in district_block.group(1).splitlines() if x.strip()]
    return numeric, district


@lru_cache(maxsize=4)
def load_artifacts(target: str):
    cfg = PROD[target]
    # Suppress only the expected XGBoost GPU-to-CPU warning on systems without CUDA.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*Device is changed from GPU to CPU.*")
        warnings.filterwarnings("ignore", message=r".*Changing updater from.*")
        if cfg["model_type"] == "xgb":
            model = joblib.load(MODEL_DIR / cfg["model_file"])
        else:
            # Lazy import: keep Streamlit startup fast; TensorFlow loads only when a neural model is used.
            import tensorflow as tf
            model = tf.keras.models.load_model(MODEL_DIR / cfg["model_file"])
    target_scaler = joblib.load(MODEL_DIR / cfg["scaler_file"])
    numeric_scaler = joblib.load(PROCESSED_DIR / "numeric_feature_scaler.joblib")
    numeric_features, district_features = _load_feature_spec(PROCESSED_DIR / cfg["features_file"])
    return model, target_scaler, numeric_scaler, numeric_features, district_features


def classify_spei(value: float) -> tuple[str, str]:
    if value <= -2.5:
        return "Extreme Drought", "Critical"
    if value <= -2.0:
        return "Severe Drought", "High"
    if value <= -1.5:
        return "Moderate Drought", "Moderate"
    if value <= -1.0:
        return "Mild Drought", "Watch"
    return "No Drought", "Normal"


def _standardize_uploaded_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    rename = {}
    for c in out.columns:
        if "date" == c or "datetime" == c:
            rename[c] = "date"
        elif "rain" in c:
            rename[c] = "rainfall"
        elif c in {"pet", "potential_evapotranspiration"}:
            rename[c] = "pet"
        elif "relative_humidity" in c or c in {"rh", "humidity"}:
            rename[c] = "rh"
        elif "solar" in c:
            rename[c] = "solar"
        elif "wind" in c:
            rename[c] = "wind"
        elif "soil" in c and "moist" in c:
            rename[c] = "soil_moisture"
    out = out.rename(columns=rename)
    if "date" not in out.columns:
        raise ValueError("Your file needs a 'date' column.")
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return out


def engineer_monthly_from_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw daily climate data to the same monthly engineered structure used in training."""
    df = _standardize_uploaded_columns(df)
    needed = ["rainfall", "pet", "rh", "solar", "wind", "soil_moisture"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing daily climate columns: {missing}")
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        df.groupby("month")
        .agg({
            "rainfall": "sum",
            "pet": "sum",
            "rh": "mean",
            "solar": "mean",
            "wind": "mean",
            "soil_moisture": "mean",
        })
        .reset_index()
        .rename(columns={"month": "date"})
    )
    return add_engineered_features(monthly)


def add_engineered_features(monthly: pd.DataFrame) -> pd.DataFrame:
    out = monthly.copy().sort_values("date").reset_index(drop=True)
    out["water_balance"] = out["rainfall"] - out["pet"]
    month_num = out["date"].dt.month
    out["month_sin"] = np.sin(2 * np.pi * month_num / 12)
    out["month_cos"] = np.cos(2 * np.pi * month_num / 12)
    out["rainfall_3m_sum"] = out["rainfall"].rolling(3).sum()
    out["pet_3m_sum"] = out["pet"].rolling(3).sum()
    out["wb_3m_sum"] = out["water_balance"].rolling(3).sum()
    out["rainfall_6m_sum"] = out["rainfall"].rolling(6).sum()
    out["pet_6m_sum"] = out["pet"].rolling(6).sum()
    out["wb_6m_sum"] = out["water_balance"].rolling(6).sum()
    out["rainfall_12m_sum"] = out["rainfall"].rolling(12).sum()
    out["pet_12m_sum"] = out["pet"].rolling(12).sum()
    out["wb_12m_sum"] = out["water_balance"].rolling(12).sum()
    out["soil_3m_mean"] = out["soil_moisture"].rolling(3).mean()
    out["rh_3m_mean"] = out["rh"].rolling(3).mean()
    out["soil_6m_mean"] = out["soil_moisture"].rolling(6).mean()
    out["rh_6m_mean"] = out["rh"].rolling(6).mean()
    out["soil_12m_mean"] = out["soil_moisture"].rolling(12).mean()
    out["rh_12m_mean"] = out["rh"].rolling(12).mean()
    return out


def load_demo_monthly(district: str) -> pd.DataFrame:
    path = BASE_DIR / "demo_data" / f"{district}_monthly_final.csv"
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def prepare_input(monthly_df: pd.DataFrame, district: str, target: str):
    if district not in DISTRICTS:
        raise ValueError(f"Unsupported district: {district}")
    if target not in PROD:
        raise ValueError(f"Unsupported target: {target}")

    numeric_features, _ = _load_feature_spec(
        PROCESSED_DIR / PROD[target]["features_file"]
    )

    df = monthly_df.copy()
    if "date" not in df.columns:
        raise ValueError("Input data must contain a 'date' column.")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    base_cols = ["rainfall", "pet", "rh", "solar", "wind", "soil_moisture"]
    raw_present = all(c in df.columns for c in base_cols)
    engineered_present = all(c in df.columns for c in RAW_NUMERIC_FEATURES)

    if raw_present and not engineered_present:
        # A daily upload has repeated months; a monthly file has one row per month.
        duplicated_months = df["date"].dt.to_period("M").duplicated().any()
        if duplicated_months:
            df = engineer_monthly_from_daily(df)
        else:
            df = add_engineered_features(df)

    missing_numeric = [c for c in RAW_NUMERIC_FEATURES if c not in df.columns]
    if missing_numeric:
        raise ValueError(
            "Input is missing engineered monthly features. "
            f"Missing: {missing_numeric[:8]}{' ...' if len(missing_numeric) > 8 else ''}"
        )

    if len(df) < LOOKBACK:
        raise ValueError(f"Need at least {LOOKBACK} monthly rows; received {len(df)}.")

    window_df = df.tail(LOOKBACK).copy()
    if window_df[RAW_NUMERIC_FEATURES].isna().any().any():
        raise ValueError(
            "The latest 12 months contain missing engineered values. "
            "Provide at least 12 complete monthly rows."
        )

    numeric_scaler = joblib.load(PROCESSED_DIR / "numeric_feature_scaler.joblib")
    scaled_all = numeric_scaler.transform(
        window_df[RAW_NUMERIC_FEATURES].to_numpy(dtype=float)
    )
    scaled_all_df = pd.DataFrame(
        scaled_all, columns=RAW_NUMERIC_FEATURES, index=window_df.index
    )
    selected_numeric = scaled_all_df[numeric_features].to_numpy(dtype=np.float32)

    district_matrix = np.zeros((LOOKBACK, len(DISTRICTS)), dtype=np.float32)
    district_matrix[:, DISTRICTS.index(district)] = 1.0

    model_matrix = np.concatenate([selected_numeric, district_matrix], axis=1).astype(np.float32)
    return window_df, model_matrix


def predict_from_monthly(monthly_df: pd.DataFrame, district: str, target: str):
    cfg = PROD[target]
    window_df, model_matrix = prepare_input(monthly_df, district, target)
    model, target_scaler, _, _, _ = load_artifacts(target)

    if cfg["model_type"] == "neural":
        raw_pred = model.predict(model_matrix[None, :, :], verbose=0).reshape(-1, 1)
    else:
        raw_pred = model.predict(model_matrix.reshape(1, -1)).reshape(-1, 1)

    pred = float(target_scaler.inverse_transform(raw_pred)[0, 0])
    category, severity = classify_spei(pred)
    return {
        "prediction": pred,
        "category": category,
        "severity": severity,
        "last_date": window_df["date"].max(),
        "model_matrix_shape": model_matrix.shape,
    }
