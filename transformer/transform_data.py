from datetime import datetime as dt, timezone as tz

import extract_and_load.load_data as ld
import transformer.indicators as indicators
import transformer.renko as rnk
import utility.constants as const
import utility.util as util


def cal_indicators(data_f):
    return indicators.calc_and_add_indicators(data_f.copy())


def generate_renko(data_f, brick_size=5):
    return rnk.renko_data(data_f.copy(), brick_size=brick_size)


if __name__ == "__main__":
    ohlcv_df = ld.load_data()
    now_str = dt.now(tz.utc).strftime("%Y-%m-%d %H:%M:%S")
    df_filtered = ld.filter_df_by_interval(ohlcv_df, const.since, now_str)
    df_filtered = util.convert_df_timezone(df_filtered)

    df_with_indicators = cal_indicators(df_filtered)
    renko_df = generate_renko(df_filtered)
    print(df_with_indicators.tail())
    print(renko_df.tail())
