# Time series forecasting (Streamlit)

A small **Streamlit** app for **Track 1–style** forecasting: upload a CSV, clean the target, pick **Holt–Winters** (exponential smoothing), **ARIMA**, and/or **Random Forest** (lags + rolling mean), then compare **RMSE / MAE / MAPE** on a simple train/test holdout.

## What you need

- Python **3.10+** recommended (3.11+ works well)
- A CSV with a **date/time column** and at least one **numeric** column to forecast

## Setup (virtual environment)

From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

## Run the app

```bash
source .venv/bin/activate
streamlit run forecasting_app_3col.py
```

Your browser should open automatically. If not, Streamlit prints a local URL in the terminal (usually `http://localhost:8501`).

## How to use the app (quick)

1. **Step 1 — Upload** your CSV.
2. **Step 2 — Clean & split**  
   Choose the **date column** and **target** column, pick how to handle **missing values**, and set **train %** (first part of the timeline = train, rest = test).
3. **Step 3 — Models**  
   Turn models on/off. Use **Apply recommended settings** if you want a simple starting point (including a guessed seasonal length when the date spacing looks regular).
4. **Step 4 — Run**  
   Set **forecast horizon** (steps after the test period), tweak options if you want, click **Run forecast**, then read plots + the metrics table.

## Files in this folder

| File | Purpose |
|------|---------|
| `forecasting_app_3col.py` | Streamlit application |
| `requirements.txt` | Python dependencies for this app |
| `README.md` | This file |
| `airline_passengers.csv` | Example monthly series |
| `US_macro_monthly.csv` / `US_macro_Quarterly.csv` | Example macro data |

## Models (high level)

- **Holt–Winters (statsmodels `ExponentialSmoothing`)** — trend + optional fixed seasonal period.
- **ARIMA (statsmodels `ARIMA`)** — fixed `(p,d,q)` orders you choose (no auto-search).
- **Random Forest (`sklearn`)** — uses **lag features** and a **rolling mean** you configure.

## Notes

- Metrics are computed on the **test** slice only (the holdout after your train %).
- If a model errors (bad orders, too little data), try simpler settings or another model.

## License / attribution

Course materials may originate from **Deep_forecasting-USU** (USU). This folder can also be maintained as a standalone mini-project for assignments and demos.
