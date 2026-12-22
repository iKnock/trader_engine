import numpy as np

import transformer.renko as rnk


def test_renko_dfr_generates_bar_num(sample_ohlcv):
    renko_df = rnk.renko_dfr(sample_ohlcv)
    assert not renko_df.empty
    assert "bar_num" in renko_df.columns
    assert renko_df["bar_num"].notna().all()
    assert renko_df["date"].is_unique


def test_slope_monotonic_and_flat():
    up = np.linspace(0.0, 10.0, 20)
    up_slopes = rnk.slope(up, 5)
    assert len(up_slopes) == 20
    assert np.allclose(up_slopes[4:], 45.0, atol=1e-6)

    flat = np.full(20, 50.0)
    flat_slopes = rnk.slope(flat, 5)
    assert len(flat_slopes) == 20
    assert np.allclose(flat_slopes, 0.0)
