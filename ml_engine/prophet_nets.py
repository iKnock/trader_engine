import logging
from datetime import datetime as dt

import numpy as np
import pandas as pd
from matplotlib import pyplot
from prophet import Prophet
from prophet.plot import add_changepoints_to_plot
from sklearn.metrics import mean_absolute_error

import extract_and_load.load_data as ld
from extract_and_load import extract_data_yahoo
import utility.constants as const
import utility.util as util

logger = logging.getLogger(__name__)


def prep_prophet_training_input(df=None):
    df = ld.load_data() if df is None else df.copy()
    df_prop = util.convert_df_timezone(df)
    out = pd.DataFrame(
        {
            "ds": pd.to_datetime(df_prop.index).tz_localize(None),
            "y": df_prop["CLOSE"].astype(float).to_numpy(),
            "cap": df_prop["VOLUME"].astype(float).to_numpy(),
        }
    )
    out = out.drop_duplicates(subset=["ds"], keep="last").reset_index(drop=True)
    return out


def create_train_test_set(df, train_ratio=0.7):
    split = max(1, int(train_ratio * len(df)))
    return {
        "train_df": df.iloc[:split].reset_index(drop=True),
        "test_df": df.iloc[split:].reset_index(drop=True),
    }


def pre_future_val(pred_start_date, prediction_length, freq="30min"):
    future_dates = pd.date_range(start=pred_start_date, periods=prediction_length, freq=freq)
    return pd.DataFrame({"ds": future_dates})


def create_fit_prophet_model(df, change_pt_prior_scale=0.05):
    model = Prophet(changepoint_prior_scale=change_pt_prior_scale)
    model.fit(df)
    return model


def save_prediction_csv(df, filename="btc_eur-pred-1.csv"):
    out_dir = const.PREDICTION_DIR / "btc_eur"
    out_dir.mkdir(parents=True, exist_ok=True)
    full_path = out_dir / filename
    df.to_csv(full_path, sep="\t")
    logger.info("Saved Prophet prediction to %s", full_path)
    return full_path


def get_yahoo_hourly_candle(tickers=None):
    tickers = tickers or ["MSFT", "AAPL", "GOOG"]
    return {ticker: extract_data_yahoo.read_candle_yahoo(ticker, "1y", "1h") for ticker in tickers}


def pre_yahoo_data(ticker="AAPL", change_pt_prior_scale=0.05):
    candles = get_yahoo_hourly_candle([ticker])
    df_ticker = candles[ticker][ticker].copy()
    df_ticker = util.convert_df_timezone(df_ticker)

    price_col = "Adj Close" if "Adj Close" in df_ticker.columns else "Close"
    df_prop = pd.DataFrame(
        {
            "ds": pd.to_datetime(df_ticker.index).tz_localize(None),
            "y": df_ticker[price_col].astype(float).to_numpy(),
        }
    ).drop_duplicates(subset=["ds"], keep="last")

    split_dict = create_train_test_set(df_prop)
    train_set = split_dict["train_df"]
    test_set = split_dict["test_df"]

    model = create_fit_prophet_model(train_set, change_pt_prior_scale=change_pt_prior_scale)
    forecast_test_set = model.predict(test_set[["ds"]])
    return {"forecast": forecast_test_set, "model": model, "test_set": test_set}


def forecast_model(change_pt_prior_scale=0.8, future_periods=480, show_plots=False):
    df_prop = prep_prophet_training_input()
    split_dict = create_train_test_set(df_prop)
    train_set = split_dict["train_df"]
    test_set = split_dict["test_df"]

    model = create_fit_prophet_model(train_set[["ds", "y"]], change_pt_prior_scale=change_pt_prior_scale)

    pred_start_date = pd.Timestamp(train_set["ds"].iloc[-1])
    future_values = pre_future_val(pred_start_date, future_periods)
    forecast = model.predict(future_values)
    forecast_test_set = model.predict(test_set[["ds"]])

    if show_plots:
        fig_forecast = model.plot(forecast)
        add_changepoints_to_plot(fig_forecast.gca(), model, forecast)
        model.plot_components(forecast)
        pyplot.show()

    return {"forecast": forecast_test_set, "future_forecast": forecast, "model": model, "test_set": test_set}


def calc_mae(test_set, forecast_test_set):
    mae = float(mean_absolute_error(test_set["y"], forecast_test_set["yhat"]))
    logger.info("Prophet MAE: %.3f", mae)
    return mae


def run():
    result = forecast_model()
    forecast = result["forecast"]
    cols = [c for c in ["ds", "trend", "yhat_lower", "yhat_upper", "trend_lower", "trend_upper", "yhat"] if c in forecast.columns]
    save_prediction_csv(forecast[cols])
    calc_mae(result["test_set"], forecast)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
