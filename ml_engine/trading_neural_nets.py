import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras

import extract_and_load.load_data as ld
import utility.util as util

logger = logging.getLogger(__name__)


def split_and_scale_series(close_series, train_ratio=0.7):
    """Chronologically split close prices and fit MinMaxScaler ONLY on the training split."""
    values = close_series.astype(float).to_numpy().reshape(-1, 1)
    dates = pd.to_datetime(close_series.index)

    split = max(2, int(train_ratio * len(values)))
    train_raw = values[:split]
    test_raw = values[split:]

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw) if len(test_raw) > 0 else np.empty((0, 1))

    x_train = train_scaled[:-1].reshape(-1, 1, 1)
    y_train = train_scaled[1:, 0]
    x_test = test_scaled[:-1].reshape(-1, 1, 1) if len(test_scaled) > 1 else np.empty((0, 1, 1))
    y_test = test_scaled[1:, 0] if len(test_scaled) > 1 else np.empty((0,))

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "date_train": dates[1:split],
        "date_test": dates[split + 1 :],
        "scaler": scaler,
    }


def create_lstm_model(x_train_data, units=150, dropout=0.3):
    """Build a 3-layer stacked LSTM returning a scalar next-step prediction."""
    inputs = keras.layers.Input(shape=(x_train_data.shape[1], x_train_data.shape[2]))
    x = keras.layers.LSTM(units, return_sequences=True)(inputs)
    x = keras.layers.Dropout(dropout)(x)
    x = keras.layers.LSTM(units, return_sequences=True)(x)
    x = keras.layers.Dropout(dropout)(x)
    x = keras.layers.LSTM(units, return_sequences=False)(x)
    outputs = keras.layers.Dense(1, activation="linear")(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer="adam", loss="mse")
    return model


# Backward-compatible alias for previous typo
create_lstm_modle = create_lstm_model


def create_lstm_model_multi_var(x_train_data, units=150, dropout=0.3):
    X, y = x_train_data[:, [0, 1]], x_train_data[:, [2, 3]]
    X = X.reshape(X.shape[0], 1, X.shape[1])

    inputs = keras.layers.Input(shape=(X.shape[1], X.shape[2]))
    x = keras.layers.LSTM(units, return_sequences=True)(inputs)
    x = keras.layers.Dropout(dropout)(x)
    x = keras.layers.LSTM(units, return_sequences=True)(x)
    x = keras.layers.Dropout(dropout)(x)
    x = keras.layers.LSTM(units, return_sequences=False)(x)
    outputs = keras.layers.Dense(y.shape[1], activation="linear")(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer="adam", loss="mse")
    return model, X, y


create_lstm_modle_multi_var = create_lstm_model_multi_var


def train_data(model, x_train, y_train, epochs=20, batch_size=32, validation_split=0.2):
    return model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=1,
    )


def format_prediction_data(predicted):
    flat = np.asarray(predicted).reshape(-1)
    return pd.DataFrame({"predictions": flat})


def make_future_prediction(trained_model, x_test, steps=48):
    """Predict over x_test and recursively roll forward `steps` future bars."""
    predicted = trained_model.predict(x_test, verbose=0).reshape(-1)
    prediction_list = []
    current = np.array([[[float(predicted[-1])]]], dtype=float)
    for _ in range(steps):
        next_val = float(trained_model.predict(current, verbose=0).ravel()[0])
        prediction_list.append(next_val)
        current = np.array([[[next_val]]], dtype=float)

    tot_prediction = np.concatenate([predicted, np.asarray(prediction_list)])
    return format_prediction_data(tot_prediction)


def train_lstm_model(df=None, epochs=20):
    df = ld.load_data() if df is None else df.copy()
    df = util.convert_df_timezone(df).sort_index(ascending=True)
    bundle = split_and_scale_series(df["CLOSE"])

    model = create_lstm_model(bundle["x_train"])
    train_data(model, bundle["x_train"], bundle["y_train"], epochs=epochs)

    bundle["model"] = model
    return bundle


def make_prediction(df=None, epochs=20):
    trained = train_lstm_model(df=df, epochs=epochs)
    preds = trained["model"].predict(trained["x_test"], verbose=0)
    prediction_df = format_prediction_data(preds)
    return {
        "predicted_df": prediction_df,
        "y_test": trained["y_test"],
        "scaler": trained["scaler"],
        "model": trained["model"],
    }


def plot_data(show=True):
    res = make_prediction()
    scaler = res["scaler"]
    pred_inv = scaler.inverse_transform(res["predicted_df"][["predictions"]].to_numpy()).ravel()
    actual_inv = scaler.inverse_transform(res["y_test"].reshape(-1, 1)).ravel()

    plt.figure(figsize=(14, 6))
    plt.plot(pred_inv, label="Predicted")
    plt.plot(actual_inv, label="Actual")
    plt.legend()
    plt.title("LSTM Predicted vs Actual Close Price")
    if show:
        plt.show()


def save_lstm_bundle(model, scaler, directory):
    """Persist Keras LSTM model (.keras) and fitted MinMaxScaler (.joblib) together."""
    from pathlib import Path
    import joblib

    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "lstm_model.keras"
    scaler_path = out_dir / "scaler.joblib"
    model.save(model_path)
    joblib.dump(scaler, scaler_path)
    return {"model_path": model_path, "scaler_path": scaler_path}


def load_lstm_bundle(directory):
    """Load persisted Keras LSTM model and MinMaxScaler from directory."""
    from pathlib import Path
    import joblib

    in_dir = Path(directory)
    model = keras.models.load_model(in_dir / "lstm_model.keras")
    scaler = joblib.load(in_dir / "scaler.joblib")
    return {"model": model, "scaler": scaler}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    plot_data()
