"""Chronological retail forecast selection, fitting, and evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

RANDOM_STATE = 42


def make_lag_features(values: list[float], week: int) -> list[float]:
    def lag(n: int) -> float:
        return values[-n] if len(values) >= n else values[0]
    return [
        lag(1), lag(2), lag(4), lag(8), lag(12),
        float(np.mean(values[-4:])), float(np.mean(values[-8:])),
        np.sin(2 * np.pi * week / 52), np.cos(2 * np.pi * week / 52),
    ]


FORECAST_HORIZON = 8
MINIMUM_FORECAST_HISTORY = 52
MAXIMUM_FORECAST_ORIGINS = 5


def rolling_weekly_forecasts(
    trans: pd.DataFrame, max_origins: int = MAXIMUM_FORECAST_ORIGINS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit each model and choose its forecast scope using only history available at the origin."""
    if max_origins < 1:
        raise ValueError("Select at least one backtest origin")
    valid = trans.loc[
        (trans["quantity"] > 0) & (trans["sales_value"] > 0)
        & trans["commodity_desc"].notna() & trans["week_no"].notna()
    ]
    if valid.empty:
        raise ValueError("Weekly forecasts require positive commodity sales")
    weekly = (
        valid.groupby(["week_no", "commodity_desc"])["sales_value"].sum()
        .unstack(fill_value=0.0).sort_index(axis="columns")
    )
    weeks = np.arange(int(weekly.index.min()), int(weekly.index.max()) + 1)
    weekly = weekly.reindex(weeks, fill_value=0.0)
    latest = len(weeks) - FORECAST_HORIZON
    origins = sorted(
        train_end for train_end in range(latest, latest - max_origins * FORECAST_HORIZON, -FORECAST_HORIZON)
        if train_end >= MINIMUM_FORECAST_HISTORY
    )
    if not origins:
        raise ValueError("Weekly forecasts require 52 history weeks plus an 8-week test window")

    metrics, predictions, selections = [], [], []
    for train_end in origins:
        training = weekly.iloc[:train_end]
        origin = int(weeks[train_end - 1])
        test_weeks = weeks[train_end:train_end + FORECAST_HORIZON]
        history_totals = training.sum()
        top = history_totals[history_totals > 0].nlargest(5)
        for rank, (commodity, history_sales) in enumerate(top.items(), start=1):
            selections.append({
                "origin_week": origin, "test_start_week": int(test_weeks[0]),
                "test_end_week": int(test_weeks[-1]), "commodity": commodity,
                "history_rank": rank, "history_sales": float(history_sales),
            })
            train = training[commodity].to_numpy(float)
            test = weekly[commodity].iloc[train_end:train_end + FORECAST_HORIZON].to_numpy(float)
            seasonal = train[-52:-52 + FORECAST_HORIZON]
            moving = np.repeat(np.mean(train[-4:]), FORECAST_HORIZON)
            features = [
                make_lag_features(train[:idx].tolist(), int(weeks[idx]))
                for idx in range(12, len(train))
            ]
            rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1)
            rf.fit(np.asarray(features), train[12:])
            history = train.tolist()
            rf_pred = []
            for week in test_weeks:
                pred = max(0.0, float(rf.predict([make_lag_features(history, int(week))])[0]))
                rf_pred.append(pred)
                history.append(pred)

            model_preds = {
                "Seasonal Naive": seasonal,
                "Moving Average (4 weeks)": moving,
                "Random Forest": np.asarray(rf_pred),
            }
            for model, pred in model_preds.items():
                abs_error_sum = float(np.abs(test - pred).sum())
                actual_sum = float(np.abs(test).sum())
                metrics.append({
                    "origin_week": origin, "commodity": commodity, "model": model,
                    "mae": float(mean_absolute_error(test, pred)),
                    "rmse": float(np.sqrt(mean_squared_error(test, pred))),
                    "wape_pct": abs_error_sum / actual_sum * 100 if actual_sum else np.nan,
                    "abs_error_sum": abs_error_sum, "actual_sum": actual_sum,
                })
                predictions.extend(
                    {"origin_week": origin, "commodity": commodity, "week_no": int(week), "model": model,
                     "actual_sales": float(actual), "predicted_sales": float(predicted)}
                    for week, actual, predicted in zip(test_weeks, test, pred)
                )
    return pd.DataFrame(metrics), pd.DataFrame(predictions), pd.DataFrame(selections)
