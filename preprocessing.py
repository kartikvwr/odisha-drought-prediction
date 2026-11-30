from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import re
import warnings
import zipfile

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "processed"
MODEL_BUNDLE = BASE_DIR / "model_options_bundle.zip"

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

MODEL_OPTIONS = {
    "BiGRU": {
        "label": "⭐ BiGRU — Preferred",
        "model_file": "FINAL__SPEI12__RAW__BiGRU.keras",
        "scaler_file": "FINAL__SPEI12__RAW__BiGRU__target_scaler.joblib",
        "model_type": "neural",
        "validation_r2": 0.7471,
        "preferred": True,
        "final_test_r2": 0.787271,
        "artifact_dir": "models",
    },
    "BiLSTM": {
        "label": "BiLSTM",
        "model_file": "RAW__BiLSTM__SPEI12.keras",
        "scaler_file": "RAW__TargetScaler__SPEI12.joblib",
        "model_type": "neural",
        "validation_r2": 0.6784,
        "preferred": False,
        "artifact_dir": "models",
    },
    "XGBoost": {
        "label": "XGBoost",
        "model_file": "RAW__XGBoost__SPEI12.joblib",
        "scaler_file": "RAW__TargetScaler__SPEI12.joblib",
        "model_type": "xgb",
        "validation_r2": 0.6443,
        "preferred": False,
        "artifact_dir": "models",
    },
    "LSTM": {
        "label": "LSTM",
        "model_file": "RAW__LSTM__SPEI12.keras",
        "scaler_file": "RAW__TargetScaler__SPEI12.joblib",
        "model_type": "neural",
        "validation_r2": 0.6015,
        "preferred": False,
        "artifact_dir": "models",
    },
    "Random Forest": {
        "label": "Random Forest",
        "model_file": "RAW__RF__SPEI12.joblib",
        "scaler_file": "RAW__TargetScaler__SPEI12.joblib",
        "model_type": "rf",
        "validation_r2": 0.5917,
        "preferred": False,
        "artifact_dir": "models",
    },
}

PROD = {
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
    }
}


def _ensure_model_options() -> None:
    alternative_models = [
        cfg["model_file"]
        for key, cfg in MODEL_OPTIONS.items()
        if key != "BiGRU"
    ]
    missing_models = [
        MODEL_DIR / name
        for name in alternative_models
        if not (MODEL_DIR / name).exists()
    ]
    missing_scaler = not (PROCESSED_DIR / "RAW__TargetScaler__SPEI12.joblib").exists()

    if not missing_models and not missing_scaler:
        return

    if not MODEL_BUNDLE.exists():
        missing_names = [p.name for p in missing_models]
        if missing_scaler:
            missing_names.append("RAW__TargetScaler__SPEI12.joblib")
        raise FileNotFoundError(
            "Alternative model artifacts are missing: "
            + ", ".join(missing_names)
            + ". Upload model_options_bundle.zip to the GitHub repository root."
        )

    MODEL_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(exist_ok=True)

    allowed = {
        "models/RAW__BiLSTM__SPEI12.keras",
        "models/RAW__LSTM__SPEI12.keras",
        "models/RAW__RF__SPEI12.joblib",
        "models/RAW__XGBoost__SPEI12.joblib",
        "processed/RAW__TargetScaler__SPEI12.joblib",
    }

    with zipfile.ZipFile(MODEL_BUNDLE, "r") as archive:
        for member in archive.namelist():
            if member not in allowed:
                continue
            destination = BASE_DIR / member
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, destination.open("wb") as dst:
                dst.write(src.read())


def _load_feature_spec(path: Path) -> tuple[list[str], list[str]]:
    text = path.read_text(encoding="utf-8")
    numeric_block = re.search(r"numeric_features:\n(.*?)(?:district_features:|$)", text, re.S)
    district_block = re.search(r"district_features:\n(.*)$", text, re.S)
    if not numeric_block or not district_block:
        raise ValueError(f"Could not parse feature specification: {path}")
    numeric = [x.strip() for x in numeric_block.group(1).splitlines() if x.strip()]
    district = [x.strip() for x in district_block.group(1).splitlines() if x.strip()]
    return numeric, district


@lru_cache(maxsize=8)
def load_artifacts(model_key: str):
    if model_key not in MODEL_OPTIONS:
        raise ValueError(f"Unsupported model: {model_key}")

    _ensure_model_options()
    cfg = MODEL_OPTIONS[model_key]

    model_path = MODEL_DIR / cfg["model_file"]
    if cfg["artifact_dir"] == "processed":
        scaler_path = PROCESSED_DIR / cfg["scaler_file"]
    elif model_key == "BiGRU":
        scaler_path = MODEL_DIR / cfg["scaler_file"]
    else:
        scaler_path = PROCESSED_DIR / cfg["scaler_file"]

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*Device is changed from GPU to CPU.*")
        warnings.filterwarnings("ignore", message=r".*Changing updater from.*")
        if cfg["model_type"] in {"rf", "xgb"}:
            model = joblib.load(model_path)
        else:
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path)

    target_scaler = joblib.load(scaler_path)
    numeric_scaler = joblib.load(PROCESSED_DIR / "numeric_feature_scaler.joblib")

    features_path = PROCESSED_DIR / "FINAL__SPEI12__RAW__BiGRU__features.txt"
    numeric_features, district_features = _load_feature_spec(features_path)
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
        if c in {"date", "datetime"}:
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
    return out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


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


def engineer_monthly_from_daily(df: pd.DataFrame) -> pd.DataFrame:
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


def load_demo_monthly(district: str) -> pd.DataFrame:
    path = BASE_DIR / "demo_data" / f"{district}_monthly_final.csv"
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def prepare_input(monthly_df: pd.DataFrame, district: str, model_key: str):
    if district not in DISTRICTS:
        raise ValueError(f"Unsupported district: {district}")
    if model_key not in MODEL_OPTIONS:
        raise ValueError(f"Unsupported model: {model_key}")

    features_path = PROCESSED_DIR / "FINAL__SPEI12__RAW__BiGRU__features.txt"
    numeric_features, _ = _load_feature_spec(features_path)

    df = monthly_df.copy()
    if "date" not in df.columns:
        raise ValueError("Input data must contain a 'date' column.")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    base_cols = ["rainfall", "pet", "rh", "solar", "wind", "soil_moisture"]
    raw_present = all(c in df.columns for c in base_cols)
    engineered_present = all(c in df.columns for c in RAW_NUMERIC_FEATURES)

    if raw_present and not engineered_present:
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
            "Provide enough historical context to calculate rolling features."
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


def predict_from_monthly(monthly_df: pd.DataFrame, district: str, model_key: str):
    window_df, model_matrix = prepare_input(monthly_df, district, model_key)
    cfg = MODEL_OPTIONS[model_key]
    model, target_scaler, _, _, _ = load_artifacts(model_key)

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
