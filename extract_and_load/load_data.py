import logging
from datetime import datetime as dt, timedelta as td, timezone as tz
from pathlib import Path

import pandas as pd

import utility.constants as const
import utility.util as util

logger = logging.getLogger(__name__)


def load_data(source=None, csv_path=None, file_name=None, exchange=None):
    """Load OHLCV data from QuestDB or local CSV (with automatic CSV fallback when QuestDB is unreachable)."""
    src = (source or const.data_source).lower()
    fname = file_name or const.file_name
    exch = exchange or const.exchange

    if src == "csv" or csv_path is not None:
        resolved = Path(csv_path) if csv_path else util.resolve_raw_csv_path(exch, fname)
        logger.info("Loading OHLCV data from CSV: %s", resolved)
        dff = util.read_csv_df(resolved)
    else:
        try:
            payload = util.run_query(const.host, f"SELECT * from '{fname}'")
            dataset = payload.get("dataset")
            if not dataset:
                raise ValueError(f"QuestDB returned empty dataset for table '{fname}'")
            dff = util.format_candle_data(pd.DataFrame(dataset))
        except Exception as exc:
            fallback_path = util.resolve_raw_csv_path(exch, fname)
            if fallback_path.exists():
                logger.warning(
                    "QuestDB load failed (%s); falling back to local CSV %s", exc, fallback_path
                )
                dff = util.read_csv_df(fallback_path)
            else:
                raise RuntimeError(
                    f"Failed to load data from QuestDB ({exc}) and no local CSV found at {fallback_path}. "
                    "Extract data first or specify --csv-path."
                ) from exc

    dff = dff[~dff.index.duplicated(keep="last")]
    dff = dff.sort_index(axis=0, ascending=True, na_position="last")
    return dff


def since_from_duration(duration, unit="hours"):
    now = dt.now(tz.utc)
    if unit in ("hours", "hr", "h"):
        return now - td(hours=duration)
    if unit in ("days", "d"):
        return now - td(days=duration)
    if unit in ("minutes", "min", "m"):
        return now - td(minutes=duration)
    raise ValueError(f"Unsupported duration unit: {unit}")


def filter_df_by_interval(data_frame, from_date, to_date):
    """Filter a DatetimeIndex DataFrame by inclusive [from_date, to_date] string bounds."""
    data_f = data_frame.copy()
    start_dt = dt.strptime(from_date, "%Y-%m-%d %H:%M:%S")
    end_dt = dt.strptime(to_date, "%Y-%m-%d %H:%M:%S")
    date_index = pd.to_datetime(data_f.index).tz_localize(None)
    return data_f[(date_index >= start_dt) & (date_index <= end_dt)]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = load_data()
    print(df.head())
