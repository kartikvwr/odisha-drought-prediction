# Odisha Drought Forecasting — Streamlit Deployment

This repository contains the **saved production models** from the final leakage-controlled Kaggle run plus an inference-only Streamlit app.

## Production models

- SPEI1 → LASSO + BiGRU
- SPEI3 → RAW + XGBoost
- SPEI6 → RAW + BiGRU
- SPEI12 → RAW + BiGRU

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app does **not retrain** any model.

For a presentation, choose a district and SPEI horizon and click **Use Built-in Demo Data**.
