import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_ohlcv():
    """Generate a deterministic 300-bar synthetic OHLCV DataFrame with trends and volume spikes."""
    rng = np.random.default_rng(42)
    n = 300
    dates = pd.date_range("2022-06-01 00:00:00", periods=n, freq="15min", tz="UTC")
    # Smooth trend + sine wave + small noise so indicators, Renko, and SMAs all trigger
    t = np.linspace(0, 6 * np.pi, n)
    close = 20000.0 + 400.0 * np.sin(t) + 2.0 * np.arange(n) + rng.normal(0, 15, n)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + np.abs(rng.normal(15, 5, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(15, 5, n))
    volume = rng.uniform(5.0, 20.0, n)
    # Inject a few volume spikes for breakout tests
    volume[50] = 80.0
    volume[120] = 95.0
    volume[200] = 90.0

    return pd.DataFrame(
        {
            "OPEN": open_,
            "HIGH": high,
            "LOW": low,
            "CLOSE": close,
            "VOLUME": volume,
        },
        index=pd.DatetimeIndex(dates, name="DATE"),
    )
