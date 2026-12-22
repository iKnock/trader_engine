import numpy as np
import pandas as pd

from extract_and_load.eda_sql import run_sql_eda


def test_sql_eda_detects_gaps_anomalies_and_outliers(sample_ohlcv):
    df = sample_ohlcv.copy()
    # Inject a known OHLC anomaly (HIGH < LOW) and a 10% return outlier
    df.iloc[10, df.columns.get_loc("HIGH")] = df.iloc[10]["LOW"] - 5.0
    df.iloc[20, df.columns.get_loc("CLOSE")] = df.iloc[19]["CLOSE"] * 1.12
    # Drop one bar to create a 30-minute gap (expected 15m)
    df = df.drop(df.index[30])

    report = run_sql_eda(df, expected_timeframe="15m", outlier_ret_threshold=0.05)

    assert report["summary"]["row_count"] == len(df)
    assert report["summary"]["duplicate_timestamps"] == 0
    assert report["data_quality"]["high_below_low"] == 1
    assert report["data_quality"]["missing_candle_gaps"] == 1
    assert len(report["return_outliers"]) >= 1
    assert len(report["hourly_profile_utc"]) > 0
