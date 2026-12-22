import logging
from math import sqrt

from matplotlib import pyplot
import numpy as np
from pandas import DataFrame, Series, concat
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.models import Sequential

import extract_and_load.load_data as ld

logger = logging.getLogger(__name__)


def series_to_supervised(data, n_in=1, n_out=1, dropnan=True):
    """Convert a time series into a supervised learning DataFrame."""
    n_vars = 1 if isinstance(data, list) else data.shape[1]
    df = DataFrame(data)
    cols, names = [], []
    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names += [f"var{j + 1}(t-{i})" for j in range(n_vars)]
    for i in range(0, n_out):
        cols.append(df.shift(-i))
        if i == 0:
            names += [f"var{j + 1}(t)" for j in range(n_vars)]
        else:
            names += [f"var{j + 1}(t+{i})" for j in range(n_vars)]
    agg = concat(cols, axis=1)
    agg.columns = names
    if dropnan:
        agg.dropna(inplace=True)
    return agg


def difference(dataset, interval=1):
    """Compute first-order differenced series."""
    arr = np.asarray(dataset, dtype=float)
    return Series(arr[interval:] - arr[:-interval])


def prepare_data(series, n_test, n_lag, n_seq):
    """Prepare differenced, leak-free scaled train/test sets for multi-step LSTM forecasting."""
    raw_values = series.astype(float).to_numpy()
    diff_values = difference(raw_values, 1).to_numpy().reshape(-1, 1)

    supervised_raw = series_to_supervised(diff_values, n_lag, n_seq).to_numpy()
    if n_test >= len(supervised_raw):
        raise ValueError(f"n_test ({n_test}) must be smaller than supervised sample count ({len(supervised_raw)})")

    train_raw = supervised_raw[:-n_test]
    test_raw = supervised_raw[-n_test:]

    # Fit scaler strictly on training differences to avoid look-ahead leakage
    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.fit(train_raw.reshape(-1, 1))

    train = scaler.transform(train_raw.reshape(-1, 1)).reshape(train_raw.shape)
    test = scaler.transform(test_raw.reshape(-1, 1)).reshape(test_raw.shape)
    return scaler, train, test


def fit_lstm(train, n_lag, n_seq, n_batch, nb_epoch, n_neurons):
    X, y = train[:, 0:n_lag], train[:, n_lag:]
    X = X.reshape(X.shape[0], 1, X.shape[1])

    model = Sequential()
    model.add(LSTM(n_neurons, batch_input_shape=(n_batch, X.shape[1], X.shape[2]), stateful=True))
    model.add(Dense(y.shape[1]))
    model.compile(loss="mean_squared_error", optimizer="adam")

    for epoch in range(nb_epoch):
        model.fit(X, y, epochs=1, batch_size=n_batch, verbose=0, shuffle=False)
        model.reset_states()
        logger.debug("Completed epoch %d/%d", epoch + 1, nb_epoch)
    return model


def forecast_lstm(model, X, n_batch):
    X_in = X.reshape(1, 1, len(X))
    forecast = model.predict(X_in, batch_size=n_batch, verbose=0)
    return [float(x) for x in forecast[0, :]]


def make_forecasts(model, n_batch, train, test, n_lag, n_seq):
    forecasts = []
    for i in range(len(test)):
        X = test[i, 0:n_lag]
        forecasts.append(forecast_lstm(model, X, n_batch))
    return forecasts


def inverse_difference(last_ob, forecast):
    inverted = [float(forecast[0] + last_ob)]
    for i in range(1, len(forecast)):
        inverted.append(float(forecast[i] + inverted[i - 1]))
    return inverted


def inverse_transform(series, forecasts, scaler, n_test):
    inverted = []
    for i, fc in enumerate(forecasts):
        arr = np.array(fc, dtype=float).reshape(-1, 1)
        inv_scale = scaler.inverse_transform(arr).ravel()
        index = len(series) - n_test + i - 1
        last_ob = float(series.iloc[index])
        inverted.append(inverse_difference(last_ob, inv_scale))
    return inverted


def evaluate_forecasts(test, forecasts, n_lag, n_seq):
    rmses = []
    for i in range(n_seq):
        actual = [row[i] for row in test]
        predicted = [forecast[i] for forecast in forecasts]
        rmse = sqrt(mean_squared_error(actual, predicted))
        logger.info("t+%d RMSE: %.6f", i + 1, rmse)
        rmses.append(rmse)
    return rmses


def plot_forecasts(series, forecasts, n_test, show=True):
    pyplot.plot(series.values)
    for i, fc in enumerate(forecasts):
        off_s = len(series) - n_test + i - 1
        off_e = off_s + len(fc) + 1
        xaxis = list(range(off_s, off_e))
        yaxis = [series.values[off_s]] + fc
        pyplot.plot(xaxis, yaxis, color="red")
    if show:
        pyplot.show()


def run(n_lag=1, n_seq=3, n_test=None, n_epochs=20, n_batch=1, n_neurons=1, show_plots=False):
    df = ld.load_data()
    ds_series = Series(df["CLOSE"], index=df.index)
    n_test = n_test or max(10, int(0.2 * len(ds_series)))

    scaler, train, test = prepare_data(ds_series, n_test, n_lag, n_seq)
    model = fit_lstm(train, n_lag, n_seq, n_batch, n_epochs, n_neurons)
    forecasts = make_forecasts(model, n_batch, train, test, n_lag, n_seq)

    offset = n_test + n_seq - 1
    forecasts_original = inverse_transform(ds_series, forecasts, scaler, offset)
    actual = inverse_transform(ds_series, [row[n_lag:] for row in test], scaler, offset)
    rmses = evaluate_forecasts(actual, forecasts_original, n_lag, n_seq)
    if show_plots:
        plot_forecasts(ds_series, forecasts_original, offset, show=True)
    return rmses


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
