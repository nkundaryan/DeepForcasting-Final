# Author: Prof. Pedram Jahangiry (original) — extended for Track 1 assignment
# Date: 2024-10-10

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore", category=UserWarning)


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def mape_pct(y_true, y_pred) -> float:
    """MAPE in %; ignores zeros in actuals."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > 1e-12
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def train_test_split_series(y: pd.Series, train_frac: float):
    split = max(1, int(len(y) * train_frac))
    split = min(split, len(y) - 1)
    return y.iloc[:split], y.iloc[split:]


def infer_step_delta(index: pd.DatetimeIndex) -> pd.Timedelta:
    freq = pd.infer_freq(index)
    if freq is not None:
        off = pd.tseries.frequencies.to_offset(freq)
        delta = getattr(off, "delta", None)
        if delta is not None:
            return delta
        dr = pd.date_range(pd.Timestamp("2000-01-01"), periods=2, freq=freq)
        return dr[1] - dr[0]
    if len(index) < 2:
        return pd.Timedelta(days=1)
    return (index[-1] - index[0]) / max(len(index) - 1, 1)


def future_index(last_ts: pd.Timestamp, y_index: pd.DatetimeIndex, fh: int) -> pd.DatetimeIndex:
    step = infer_step_delta(y_index)
    out = []
    t = last_ts
    for _ in range(fh):
        t = t + step
        out.append(t)
    return pd.DatetimeIndex(out)


def apply_missing(y: pd.Series, mode: str) -> pd.Series:
    y = y.copy()
    if mode == "Drop rows with missing target":
        return y.dropna()
    if mode == "Forward fill":
        return y.ffill().bfill()
    if mode == "Time interpolate":
        return y.interpolate(method="time").ffill().bfill()
    return y


def suggest_seasonal_period(dt_index: pd.DatetimeIndex) -> tuple[int | None, str]:
    """
    Suggest a simple seasonal period based on inferred datetime frequency.
    Returns (period, explanation). period=None if unknown.
    """
    freq = pd.infer_freq(dt_index)
    if not freq:
        return None, "Could not infer a regular frequency from the date column."

    f = str(freq).upper()
    # Common cases for class datasets
    if "M" in f:  # month start/end
        return 12, f"Detected monthly data ({freq}). A common season length is 12 (one year)."
    if "Q" in f:
        return 4, f"Detected quarterly data ({freq}). A common season length is 4 (one year)."
    if "W" in f:
        return 52, f"Detected weekly data ({freq}). A common season length is 52 (one year)."
    if "D" in f:
        return 7, f"Detected daily data ({freq}). A common season length is 7 (weekly pattern)."
    if "H" in f:
        return 24, f"Detected hourly data ({freq}). A common season length is 24 (daily pattern)."
    if "A" in f or "Y" in f:
        return None, f"Detected yearly data ({freq}). Seasonality is usually not needed."

    return None, f"Detected frequency ({freq}), but no simple season length was chosen automatically."


def forecast_holt_winters(
    y_train: pd.Series, y_test: pd.Series, fh: int, seasonal: bool, seasonal_periods: int
):
    # Fit on train only; forecast through test + future for aligned indices
    n_test, n_future = len(y_test), fh
    if seasonal and seasonal_periods > 1 and len(y_train) >= 2 * seasonal_periods:
        model = ExponentialSmoothing(
            y_train,
            trend="add",
            seasonal="add",
            seasonal_periods=seasonal_periods,
            initialization_method="estimated",
        )
    else:
        model = ExponentialSmoothing(y_train, trend="add", seasonal=None, initialization_method="estimated")
    fit = model.fit(optimized=True)
    fc = fit.forecast(steps=n_test + n_future)
    y_pred = pd.Series(fc[:n_test], index=y_test.index, name="pred")
    y_future = pd.Series(fc[n_test:], index=future_index(y_test.index[-1], y_train.index, fh), name="pred")
    return y_pred, y_future


def forecast_arima(y_train: pd.Series, y_test: pd.Series, fh: int, order: tuple):
    n_test, n_future = len(y_test), fh
    fit = ARIMA(y_train, order=order).fit()
    fc = fit.forecast(steps=n_test + n_future)
    fc = np.asarray(fc, dtype=float).ravel()
    y_pred = pd.Series(fc[:n_test], index=y_test.index, name="pred")
    y_future = pd.Series(fc[n_test:], index=future_index(y_test.index[-1], y_train.index, fh), name="pred")
    return y_pred, y_future


def build_tabular_features(series: np.ndarray, t: int, n_lags: int, roll_window: int) -> np.ndarray | None:
    if t < max(n_lags, roll_window):
        return None
    lags = series[t - n_lags : t][::-1]
    roll = series[t - roll_window : t].mean()
    return np.concatenate([lags, [roll]])


def forecast_random_forest(
    y: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
    fh: int,
    n_lags: int,
    roll_window: int,
    n_estimators: int,
    random_state: int = 42,
):
    vals = y.astype(float).values
    n = len(vals)
    split = len(y_train)
    max_start = max(n_lags, roll_window)

    X_train, y_tr = [], []
    for t in range(max_start, split):
        feat = build_tabular_features(vals, t, n_lags, roll_window)
        if feat is not None:
            X_train.append(feat)
            y_tr.append(vals[t])
    if len(X_train) < 5:
        raise ValueError("Not enough rows after lags to train Random Forest. Shorten lags or upload more data.")

    model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, max_depth=8)
    model.fit(np.asarray(X_train), np.asarray(y_tr))

    # Test predictions using true past values
    y_pred_list = []
    for t in range(split, n):
        feat = build_tabular_features(vals, t, n_lags, roll_window)
        y_pred_list.append(float(model.predict(feat.reshape(1, -1))[0]))
    y_pred = pd.Series(y_pred_list, index=y_test.index, name="pred")

    # Recursive multi-step after last observed point
    hist = vals.copy().tolist()
    future_vals = []
    for _ in range(fh):
        t = len(hist)
        feat = build_tabular_features(np.asarray(hist, dtype=float), t, n_lags, roll_window)
        pred = float(model.predict(feat.reshape(1, -1))[0])
        future_vals.append(pred)
        hist.append(pred)
    y_future = pd.Series(
        future_vals,
        index=future_index(y.index[-1], y.index, fh),
        name="pred",
    )
    return y_pred, y_future


def plot_actual_vs_forecast(y_train: pd.Series, y_test: pd.Series, y_pred: pd.Series, title: str):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y_train.index, y_train.values, label="Train (actual)")
    ax.plot(y_test.index, y_test.values, label="Test (actual)")
    ax.plot(y_pred.index, y_pred.values, label="Test (forecast)")
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Value")
    ax.legend()
    fig.autofmt_xdate()
    return fig


def render_about():
    st.markdown(
        """
### About this app

**Dataset**  
You upload your own CSV. After upload, describe the series in your write-up (source, units, frequency). The app does not ship with a fixed dataset.

**Models**
- **Holt–Winters (Exponential smoothing)** — `statsmodels` `ExponentialSmoothing` (trend; optional seasonality with a period you set).
- **ARIMA** — `statsmodels` `ARIMA` with a fixed `(p,d,q)` order you choose (no auto-search).
- **Random Forest** — `sklearn` `RandomForestRegressor` on hand-built features: lags of the target and a rolling mean.

**Train / test split**  
A simple **holdout**: the first *X*% of time-ordered rows are **train**; the remainder are **test**. Models are fit on train only; metrics compare forecasts to **test** actuals.

**Metrics**
- **RMSE** — root mean squared error; same units as the target; punishes large errors more.
- **MAE** — mean absolute error; average error size in target units.
- **MAPE** — mean absolute percentage error; relative scale; rows where the actual is (near) zero are skipped to avoid divide-by-zero.

**Plots**  
Each plot shows training data, actual test values, and the model’s **one-step-ahead style** predictions on the test range (econometric models use the fitted model’s multi-step forecast over the test horizon; Random Forest uses true lags from history when predicting the test period).
"""
    )


def main():
    st.set_page_config(layout="wide", page_title="Time Series Forecasting")
    tab_forecast, tab_about = st.tabs(["Forecast", "About"])
    with tab_about:
        render_about()

    with tab_forecast:
        st.title("Time Series Forecasting (Track 1)")
        st.caption("A simple step-by-step app. Use Next/Back to move through the workflow.")

        if "step" not in st.session_state:
            st.session_state["step"] = 1

        step_labels = {
            1: "Step 1 — Upload",
            2: "Step 2 — Clean & split",
            3: "Step 3 — Choose models",
            4: "Step 4 — Run & results",
        }

        # Optional visual indicator (users can still click it).
        # We intentionally do NOT use a widget key here; the single source of truth is st.session_state["step"].
        step = st.radio(
            "Steps",
            options=[1, 2, 3, 4],
            format_func=lambda x: step_labels[x],
            horizontal=True,
            index=int(st.session_state["step"]) - 1,
        )
        if int(step) != int(st.session_state["step"]):
            st.session_state["step"] = int(step)

        # Back / Next buttons (primary navigation)
        can_next = True
        if st.session_state["step"] == 1:
            can_next = st.session_state.get("uploaded_csv") is not None
        elif st.session_state["step"] == 2:
            can_next = st.session_state.get("y_series") is not None and st.session_state.get("target_variable") is not None
        elif st.session_state["step"] == 3:
            can_next = bool(
                st.session_state.get("use_hw", True)
                or st.session_state.get("use_arima", True)
                or st.session_state.get("use_rf", True)
            )

        nav_left, nav_right = st.columns([1, 1])
        with nav_left:
            if st.button("Back", disabled=st.session_state["step"] == 1):
                new_step = max(1, int(st.session_state["step"]) - 1)
                st.session_state["step"] = new_step
                st.rerun()
        with nav_right:
            if st.button("Next", type="primary", disabled=(st.session_state["step"] == 4 or not can_next)):
                new_step = min(4, int(st.session_state["step"]) + 1)
                st.session_state["step"] = new_step
                st.rerun()

        if st.session_state["step"] < 4 and not can_next:
            st.info("Complete this step to enable **Next**.")

        # These are used across steps
        y = None
        target_variable = None
        sp_suggest = None

        # Step 1 — Upload
        if st.session_state["step"] == 1:
            st.subheader("Upload your data")
            st.write("Upload a CSV file. You will pick the date column and target column in the next step.")
            uploaded = st.file_uploader("Upload CSV", type=["csv"])
            if uploaded is not None:
                st.session_state["uploaded_csv"] = uploaded
                st.success("File uploaded. Go to Step 2.")

        # Step 2 — Clean & split
        if st.session_state["step"] == 2:
            st.subheader("Choose columns and clean the target")

            uploaded = st.session_state.get("uploaded_csv")
            if uploaded is None:
                st.warning("Go back to Step 1 and upload a CSV first.")
            else:
                try:
                    df = pd.read_csv(uploaded)
                    if df.empty:
                        st.error("The CSV is empty.")
                    else:
                        date_col = st.selectbox("Date / time column", df.columns.tolist(), index=0)
                        st.caption("Pick the column that looks like dates (e.g., 2020-01-01).")
                        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
                        df = df.dropna(subset=[date_col]).sort_values(date_col).set_index(date_col)

                        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                        if not numeric_cols:
                            st.error("No numeric columns found for the target.")
                        else:
                            target_variable = st.selectbox("Target variable (numeric)", numeric_cols)
                            st.caption("This is the column the app will forecast into the future.")

                            missing_mode = st.radio(
                                "Missing values in target",
                                ["Drop rows with missing target", "Forward fill", "Time interpolate"],
                                horizontal=True,
                                key="missing_mode",
                            )
                            train_frac = st.slider(
                                "Train fraction (%)",
                                50,
                                95,
                                int(st.session_state.get("train_pct", 80)),
                                key="train_pct",
                            ) / 100.0

                            y = df[target_variable].copy()
                            y = apply_missing(y, missing_mode)
                            y = y.astype(float)

                            if len(y) < 10:
                                st.error("Need at least ~10 observations after cleaning. Adjust filters or data.")
                            else:
                                st.session_state["target_variable"] = target_variable
                                st.session_state["y_series"] = y
                                st.session_state["train_frac"] = float(train_frac)
                                sp_suggest, sp_msg = suggest_seasonal_period(y.index)
                                st.session_state["sp_suggest"] = sp_suggest

                                st.success(f"Ready: **{len(y)}** rows, target **{target_variable}**.")
                                st.info(sp_msg)

                                st.subheader("Preview")
                                prev_left, prev_right = st.columns([1, 1])
                                with prev_left:
                                    st.markdown("**Sample rows**")
                                    st.dataframe(y.rename("target").to_frame().head(10), use_container_width=True)
                                with prev_right:
                                    st.markdown("**Chart**")
                                    fig0, ax0 = plt.subplots(figsize=(9, 3))
                                    ax0.plot(y.index, y.values)
                                    ax0.set_title("Target over time")
                                    ax0.set_xlabel("Date")
                                    st.pyplot(fig0, use_container_width=True)

                                st.caption("Next: Step 3 (choose models).")
                except Exception as e:
                    st.error(f"Could not read or parse the file: {e}")

        # Step 3 — Choose models
        if st.session_state["step"] == 3:
            st.subheader("Pick models")
            st.caption(
                "Rule of thumb: smooth trend/seasonality → Holt–Winters; mean-reverting wiggles → ARIMA; "
                "irregular or nonlinear shape → Random Forest."
            )

            y = st.session_state.get("y_series")
            target_variable = st.session_state.get("target_variable")
            sp_suggest = st.session_state.get("sp_suggest")

            if y is None or target_variable is None:
                st.warning("Go to Step 2 and finish choosing/cleaning the target first.")
            else:
                with st.expander("Recommended settings (one click)", expanded=True):
                    if sp_suggest is not None:
                        st.write(
                            f"- **Recommended**: Holt–Winters with seasonality ON and seasonal period **{int(sp_suggest)}**."
                        )
                    else:
                        st.write(
                            "- **Recommended**: Start with Holt–Winters (seasonality OFF), and compare with ARIMA and Random Forest."
                        )
                    st.write("- ARIMA safe default for many series: (p,d,q) = (1,1,1).")
                    st.write("- Random Forest safe default: 5 lags, rolling mean window 3, 100 trees.")

                    if st.button("Apply recommended settings"):
                        st.session_state["use_hw"] = True
                        st.session_state["use_arima"] = True
                        st.session_state["use_rf"] = True

                        if sp_suggest is not None:
                            st.session_state["hw_seasonal"] = True
                            st.session_state["hw_sp"] = int(sp_suggest)
                        else:
                            st.session_state["hw_seasonal"] = False
                            st.session_state["hw_sp"] = int(st.session_state.get("hw_sp", 12))

                        st.session_state["arima_p"] = 1
                        st.session_state["arima_d"] = 1
                        st.session_state["arima_q"] = 1
                        st.session_state["rf_lags"] = 5
                        st.session_state["rf_roll"] = 3
                        st.session_state["rf_trees"] = 100
                        st.rerun()

                use_hw = st.checkbox(
                    "Holt–Winters (exponential smoothing)",
                    value=st.session_state.get("use_hw", True),
                    key="use_hw",
                    help="Classic choice when you see a steady pattern that repeats every year/quarter/month.",
                )
                use_arima = st.checkbox(
                    "ARIMA (fixed order)",
                    value=st.session_state.get("use_arima", True),
                    key="use_arima",
                    help="Models the series using its own past values and past forecast errors (no extra features).",
                )
                use_rf = st.checkbox(
                    "Random Forest (lag features)",
                    value=st.session_state.get("use_rf", True),
                    key="use_rf",
                    help="Learns nonlinear patterns from lags and a rolling average—flexible but needs enough data.",
                )

                st.caption("Next: Step 4 (run and see results).")

        # Step 4 — Run & results
        if st.session_state["step"] == 4:
            st.subheader("Run forecast and view results")
            y = st.session_state.get("y_series")
            target_variable = st.session_state.get("target_variable")
            train_frac = float(st.session_state.get("train_frac", 0.8))

            if y is None or target_variable is None:
                st.warning("Go to Step 2 and finish choosing/cleaning the target first.")
            else:
                left, right = st.columns([1.2, 2.2])

                with left:
                    st.markdown("### Settings")

                    fh = st.number_input(
                        "Forecast horizon (steps after test)",
                        min_value=1,
                        value=int(st.session_state.get("fh", 12)),
                        step=1,
                        key="fh",
                        help="How many future time steps to predict after the test period ends (e.g. 12 = one year of monthly forecasts).",
                    )
                    st.caption("Each row in your dataset = 1 step.")

                    with st.expander("Holt–Winters options", expanded=False):
                        hw_seasonal = st.checkbox(
                            "Use seasonal component",
                            value=st.session_state.get("hw_seasonal", False),
                            key="hw_seasonal",
                            help="Turn on if the line rises and falls in a regular cycle. Turn off for non-seasonal data.",
                        )
                        hw_sp = st.number_input(
                            "Seasonal period",
                            min_value=2,
                            value=int(st.session_state.get("hw_sp", 12)),
                            key="hw_sp",
                            step=1,
                            help="Number of time steps in one full seasonal cycle (12 = monthly data with yearly season).",
                        )

                    with st.expander("ARIMA order (p, d, q)", expanded=False):
                        p = st.number_input(
                            "p (AR order)",
                            min_value=0,
                            value=int(st.session_state.get("arima_p", 1)),
                            key="arima_p",
                            step=1,
                        )
                        d = st.number_input(
                            "d (differencing)",
                            min_value=0,
                            value=int(st.session_state.get("arima_d", 1)),
                            key="arima_d",
                            step=1,
                        )
                        q = st.number_input(
                            "q (MA order)",
                            min_value=0,
                            value=int(st.session_state.get("arima_q", 1)),
                            key="arima_q",
                            step=1,
                        )

                    with st.expander("Random Forest options", expanded=False):
                        n_lags = st.number_input(
                            "Number of lags",
                            min_value=1,
                            value=int(st.session_state.get("rf_lags", 5)),
                            key="rf_lags",
                            step=1,
                        )
                        roll_window = st.number_input(
                            "Rolling mean window",
                            min_value=2,
                            value=int(st.session_state.get("rf_roll", 3)),
                            key="rf_roll",
                            step=1,
                        )
                        n_estimators = st.number_input(
                            "Number of trees",
                            min_value=10,
                            value=int(st.session_state.get("rf_trees", 100)),
                            key="rf_trees",
                            step=10,
                        )

                    run_btn = st.button("Run forecast", type="primary", use_container_width=True)

                with right:
                    st.markdown("### Results")
                    st.caption("Charts and metrics will appear here after you click **Run forecast**.")

                    if run_btn:
                        selected = []
                        if st.session_state.get("use_hw", True):
                            selected.append("Holt–Winters")
                        if st.session_state.get("use_arima", True):
                            selected.append("ARIMA")
                        if st.session_state.get("use_rf", True):
                            selected.append("Random Forest")

                        if not selected:
                            st.warning("Go to Step 3 and select at least one model.")
                        else:
                            y_train, y_test = train_test_split_series(y, train_frac)
                            if len(y_test) < 2:
                                st.error("Test set is too small. Lower the train fraction or add more rows.")
                            else:
                                rows = []
                                for name in selected:
                                    try:
                                        if name == "Holt–Winters":
                                            y_pred, y_future = forecast_holt_winters(
                                                y_train,
                                                y_test,
                                                int(fh),
                                                bool(st.session_state.get("hw_seasonal", False)),
                                                int(st.session_state.get("hw_sp", 12)),
                                            )
                                        elif name == "ARIMA":
                                            y_pred, y_future = forecast_arima(
                                                y_train,
                                                y_test,
                                                int(fh),
                                                (
                                                    int(st.session_state.get("arima_p", 1)),
                                                    int(st.session_state.get("arima_d", 1)),
                                                    int(st.session_state.get("arima_q", 1)),
                                                ),
                                            )
                                        else:
                                            y_pred, y_future = forecast_random_forest(
                                                y,
                                                y_train,
                                                y_test,
                                                int(fh),
                                                int(st.session_state.get("rf_lags", 5)),
                                                int(st.session_state.get("rf_roll", 3)),
                                                int(st.session_state.get("rf_trees", 100)),
                                            )

                                        r = rmse(y_test.values, y_pred.values)
                                        a = mae(y_test.values, y_pred.values)
                                        m = mape_pct(y_test.values, y_pred.values)
                                        rows.append({"Model": name, "RMSE": r, "MAE": a, "MAPE %": m})

                                        st.markdown(f"### {name}")
                                        st.pyplot(
                                            plot_actual_vs_forecast(
                                                y_train, y_test, y_pred, f"{name} — test period"
                                            ),
                                            use_container_width=True,
                                        )
                                        with st.expander(f"{name} — future {fh} steps (table)"):
                                            st.dataframe(
                                                y_future.rename("forecast").to_frame(),
                                                use_container_width=True,
                                            )

                                    except Exception as e:
                                        st.error(f"**{name}** failed: {e}")

                                if rows:
                                    st.subheader("Metrics on the test set (lower is better)")
                                    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
