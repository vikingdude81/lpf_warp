"""Shim: original app helper -> local parquet cache via warp_io."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import warp_io


def get_historical_data(ticker: str, period: str = "1y", interval: str = "1d"):
    df = warp_io.load_history(ticker)
    n = {"1y": 252, "2y": 504, "6mo": 126}.get(period, 252)
    return df.tail(n)


def get_ticker_data(ticker: str):
    class _T:
        symbol = ticker
        @property
        def history(self):
            return lambda period="1y": get_historical_data(ticker, period)
    return _T()


def get_current_price(ticker: str) -> float:
    return float(warp_io.load_close(ticker).iloc[-1])
