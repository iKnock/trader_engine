import logging

import pandas as pd
from neuralprophet import NeuralProphet

import extract_and_load.load_data as ld
import utility.util as util

logger = logging.getLogger(__name__)


def prep_prophet_training_input(df=None):
    df = ld.load_data() if df is None else df.copy()
    df_prop = util.convert_df_timezone(df)
    out = pd.DataFrame(
        {
            "ds": pd.to_datetime(df_prop.index).tz_localize(None),
            "y": df_prop["CLOSE"].astype(float).to_numpy(),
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


def forecast_model(future_periods=30, show_plots=False):
    df_prop = prep_prophet_training_input()
    split_dict = create_train_test_set(df_prop)
    train_set = split_dict["train_df"]
    test_set = split_dict["test_df"]

    model = NeuralProphet()
    metrics = model.fit(train_set)
    forecast = model.predict(test_set)

    df_future = model.make_future_dataframe(df_prop, periods=future_periods)
    forecast_fut = model.predict(df_future)

    if show_plots:
        model.plot(forecast)
        model.plot_components(forecast)
        model.plot(forecast_fut)

    return {
        "model": model,
        "metrics": metrics,
        "forecast": forecast,
        "future_forecast": forecast_fut,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    forecast_model()
