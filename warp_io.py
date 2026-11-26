"""lpf_warp.io — local data adapter (parquet cache + Massive options API).

Replaces the yfinance/OpenBB entry points the vendored Replit modules carried.
Data sources:
  - E:/lpf_data/history/<TICK>.parquet  (daily OHLCV cache maintained by lpf_pipeline)
  - Massive /v3 options snapshot (MASSIVE_API_KEY env)
"""
from __future__ import annotations
import os
import datetime as dt
from pathlib import Path

import pandas as pd
import requests

HISTORY_DIR = Path(r"E:\lpf_data\history")
MASSIVE_BASE = "https://api.massive.com"


def list_tickers() -> list[str]:
    return sorted(p.stem for p in HISTORY_DIR.glob("*.parquet"))


def load_history(ticker: str) -> pd.DataFrame:
    """Daily OHLCV with DatetimeIndex."""
    df = pd.read_parquet(HISTORY_DIR / f"{ticker}.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def load_close(ticker: str) -> pd.Series:
    return load_history(ticker)["close"]


def load_returns(tickers: list[str], min_obs: int = 250) -> pd.DataFrame:
    """Aligned daily log-return frame across tickers."""
    cols = {}
    for t in tickers:
        try:
            s = load_close(t)
            if len(s) >= min_obs:
                cols[t] = s
        except FileNotFoundError:
            continue
    px = pd.DataFrame(cols).dropna(how="all")
    return px.pct_change().dropna(how="all")


def _key() -> str:
    k = os.environ.get("MASSIVE_API_KEY")
    if not k:
        envf = Path.home() / ".hermes" / ".env"
        if envf.exists():
            for line in envf.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if line.startswith("MASSIVE_API_KEY="):
                    k = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not k:
        raise RuntimeError("MASSIVE_API_KEY not set in environment or ~/.hermes/.env")
    return k


def _get(path: str, params: dict | None = None) -> dict | None:
    r = requests.get(MASSIVE_BASE + path,
                     headers={"Authorization": f"Bearer {_key()}", "Accept": "application/json"},
                     params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def spot(ticker: str) -> float:
    """Last cached daily close (pipeline ingests daily bars)."""
    return float(load_close(ticker).iloc[-1])


def options_chain(ticker: str) -> pd.DataFrame:
    """Current chain -> tidy DataFrame.

    Columns: expiry (date), strike, kind ('call'/'put'), bid, ask, mid,
    price, iv, delta, gamma, theta, oi, volume.
    """
    rows, params = [], {"limit": 250}
    while True:
        j = _get(f"/v3/snapshot/options/{ticker}", params)
        res = j.get("results", [])
        if not res:
            break
        for o in res:
            g = o.get("greeks") or {}
            d = o.get("details") or {}
            day = o.get("day") or {}
            strike = float(d.get("strike_price") or 0)
            exp_str = d.get("expiration_date") or ""
            kind = (d.get("contract_type") or "").lower()
            if not strike or not exp_str or kind not in ("call", "put"):
                continue
            vwap = float(day.get("vwap") or 0)
            close = float(day.get("close") or 0)
            price = vwap if vwap > 0 else close
            rows.append({
                "contract": (d.get("ticker") or o.get("ticker") or
                             f"{ticker}{exp_str.replace('-','')}{kind[0].upper()}{int(strike*1000):08d}"),
                "expiry": dt.date.fromisoformat(exp_str),
                "strike": strike,
                "kind": kind,
                "mid": price,
                "price": close,
                "iv": float(o.get("implied_volatility") or 0.0),
                "delta": float(g.get("delta") or 0.0),
                "gamma": float(g.get("gamma") or 0.0),
                "theta": float(g.get("theta") or 0.0),
                "oi": int(o.get("open_interest") or 0),
                "volume": int(day.get("volume") or 0),
            })
        if len(res) < 250:
            break
        from urllib.parse import urlparse, parse_qs
        qs = parse_qs(urlparse(j.get("next_url") or "").query)
        cursor = (qs.get("cursor") or [None])[0]
        if not cursor:
            break
        params = {"cursor": cursor, "limit": 250}
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df[(df.oi >= 10) & (df.volume >= 5) & (df.iv > 0.01)]
    return df


def time_to_expiry_years(expiry: dt.date, today: dt.date | None = None) -> float:
    today = today or dt.date.today()
    return max((expiry - today).days, 1) / 365.0
