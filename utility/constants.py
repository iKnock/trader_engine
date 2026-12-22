import os
from pathlib import Path

# Repository root and default data paths
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = Path(
    os.getenv("TRADER_RAW_DATA_DIR", str(REPO_ROOT / "extract_and_load" / "data" / "raw"))
)
PREDICTION_DIR = Path(
    os.getenv("TRADER_PREDICTION_DIR", str(REPO_ROOT / "ml_engine" / "prediction"))
)

# Storage backend: "csv" (offline default fallback) or "questdb"
data_source = os.getenv("TRADER_DATA_SOURCE", "questdb")
host = os.getenv("QUESTDB_HOST", "http://localhost:9000")

# Market & ingestion settings
file_name = os.getenv("TRADER_FILE_NAME", "BTC_euro_15_test.csv")
exchange = os.getenv("TRADER_EXCHANGE", "binance")
max_retries = int(os.getenv("TRADER_MAX_RETRIES", "3"))
symbol = os.getenv("TRADER_SYMBOL", "BTC/EUR")
candle_size = os.getenv("TRADER_CANDLE_SIZE", "15m")
since = os.getenv("TRADER_SINCE", "2020-05-29 03:05:00")
limit = int(os.getenv("TRADER_LIMIT", "1000"))

# Time & annualization settings
timezone = os.getenv("TRADER_TIMEZONE", "Europe/Rome")
asset_class = os.getenv("TRADER_ASSET_CLASS", "crypto")  # "crypto" (24/7) or "equity" (252 trading days)
min_in_day = 1440
min_in_year = 525600
candle_unit = os.getenv("TRADER_CANDLE_UNIT", "min")
