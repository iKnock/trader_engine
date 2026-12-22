from datetime import datetime as dt, timezone as tz

import numpy as np

import extract_and_load.load_data as ld
import strategy.renko_macd as rnk_macd
import transformer.transform_data as transf_data
import utility.constants as const


def latest_signal(candle_renko_merged_df, l_s=""):
    """Return the latest Renko + MACD action signal given current position state ('', 'long', 'short')."""
    if candle_renko_merged_df.empty:
        return "N/A"

    row = candle_renko_merged_df.iloc[-1]
    bar_num = row["bar_num"]
    macd_val = row["macd"]
    macd_sig = row["macd_sig"]
    macd_slope = row["macd_slope"]
    macd_sig_slope = row["macd_sig_slope"]

    if l_s == "":
        if bar_num >= 2 and macd_val > macd_sig and macd_slope > macd_sig_slope:
            return "Buy"
        if bar_num <= -2 and macd_val < macd_sig and macd_slope < macd_sig_slope:
            return "Sell"
        return "N/A"

    if l_s == "long":
        if bar_num <= -2 and macd_val < macd_sig and macd_slope < macd_sig_slope:
            return "Close_Sell"
        if macd_val < macd_sig and macd_slope < macd_sig_slope:
            return "Close"
        return "N/A"

    if l_s == "short":
        if bar_num >= 2 and macd_val > macd_sig and macd_slope > macd_sig_slope:
            return "Close_Buy"
        if macd_val > macd_sig and macd_slope > macd_sig_slope:
            return "Close"
        return "N/A"

    raise ValueError(f"Unsupported position state l_s='{l_s}'. Expected '', 'long', or 'short'.")


def trade_signal(candle_renko_merged_df, l_s=""):
    """Generate per-bar Renko + MACD action signals for the given position state ('', 'long', 'short')."""
    df = candle_renko_merged_df.copy()
    n = len(df)
    if n == 0:
        df["signal"] = np.array([], dtype=object)
        return df

    if l_s not in ("", "long", "short"):
        raise ValueError(f"Unsupported position state l_s='{l_s}'. Expected '', 'long', or 'short'.")

    bar_num = df["bar_num"].to_numpy(dtype=float)
    macd_vals = df["macd"].to_numpy(dtype=float)
    macd_sig = df["macd_sig"].to_numpy(dtype=float)
    macd_slope = df["macd_slope"].to_numpy(dtype=float)
    macd_sig_slope = df["macd_sig_slope"].to_numpy(dtype=float)

    df_signal = ["N/A"]
    for i in range(1, n):
        sig = "N/A"
        if l_s == "":
            if bar_num[i] >= 2 and macd_vals[i] > macd_sig[i] and macd_slope[i] > macd_sig_slope[i]:
                sig = "Buy"
            elif bar_num[i] <= -2 and macd_vals[i] < macd_sig[i] and macd_slope[i] < macd_sig_slope[i]:
                sig = "Sell"
        elif l_s == "long":
            if bar_num[i] <= -2 and macd_vals[i] < macd_sig[i] and macd_slope[i] < macd_sig_slope[i]:
                sig = "Close_Sell"
            elif macd_vals[i] < macd_sig[i] and macd_slope[i] < macd_sig_slope[i]:
                sig = "Close"
        elif l_s == "short":
            if bar_num[i] >= 2 and macd_vals[i] > macd_sig[i] and macd_slope[i] > macd_sig_slope[i]:
                sig = "Close_Buy"
            elif macd_vals[i] > macd_sig[i] and macd_slope[i] > macd_sig_slope[i]:
                sig = "Close"
        df_signal.append(sig)

    df["signal"] = np.array(df_signal, dtype=object)
    return df


# Backward-compatible alias
data_signal = trade_signal


def main():
    df = ld.load_data()
    now_str = dt.now(tz.utc).strftime("%Y-%m-%d %H:%M:%S")
    df = ld.filter_df_by_interval(df, const.since, now_str)
    df_with_indicators = transf_data.cal_indicators(df)
    mrg_renko = rnk_macd.merge_dfs(df_with_indicators)
    trade_sign = trade_signal(mrg_renko, "")
    print(trade_sign.tail())


if __name__ == "__main__":
    main()
