"""DSI x LPPL disagreement gauge — audits LPPL bubble calls against direct
log-periodic (Discrete Scale Invariance) evidence, live and in backtest.

Rationale (FTTF finding F3 + 2026-11-26 battery): LPPL detector can fire on
price CURVATURE without actual log-periodic oscillation. DSI measures the
oscillation directly in log-time. Disagreement = LPPL crash_prob >= 0.5 while
DSI z < 0 ("curvature-only"); Consensus = both hot.

Modes:
  python run_dsi_lppl_gauge.py [TICKERS]           live snapshot (desk universe)
  python run_dsi_lppl_gauge.py --backtest [TICKERS]  rolling replay + forward
      excess-return check (stride 15, needs >=300d history; runs minutes)

Outputs:
  outputs/YYYY-MM-DD/dsi_lppl_gauge/report.md + gauge_live.csv
  outputs/YYYY-MM-DD/dsi_lppl_gauge/backtest/<T>.csv + backtest_summary.md
"""
from __future__ import annotations
import sys, json, datetime as dt
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path[:0] = [str(BASE), str(BASE / "shims"), str(BASE / "options")]

import numpy as np
import pandas as pd
import warp_io
from run_fttf_signals import dsi_series, MELLIN_WIN, MELLIN_STRIDE
from bubble_detector import BubbleDetector

DEFAULT = ["MU", "SMH", "NVDA", "SPY", "QQQ", "IWM"]


def dsi_arrays(lp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(end_index, strength) for every rolling DSI window."""
    ends, vals = [], []
    s = dsi_series(lp)  # returns summary only; recompute per-window here
    return ends, vals  # unused; see dsi_windows below


def dsi_windows(lp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Direct per-window DSI strengths with their end indices."""
    lams = np.linspace(1.02, 1.5, 96)
    ends, strengths = [], []
    for i in range(0, len(lp) - MELLIN_WIN + 1, MELLIN_STRIDE):
        y = lp[i:i + MELLIN_WIN]
        x = np.log(np.arange(1, MELLIN_WIN + 1))
        c = np.polyfit(x, y, 1)
        yr = y - np.polyval(c, x)
        yr = yr - yr.mean()
        yr[0] = 0.0
        var = float(np.sum(yr ** 2))
        best = 0.0
        for lam in lams:
            w = np.log(lam)
            pc = float(np.sum(yr * np.cos(w * x)))
            ps = float(np.sum(yr * np.sin(w * x)))
            best = max(best, (pc * pc + ps * ps) / MELLIN_WIN)
        ends.append(i + MELLIN_WIN - 1)
        strengths.append(best / max(var, 1e-12) * 2)
    return np.array(ends), np.array(strengths)


def lppl_at(det: BubbleDetector, closes_up_to: pd.Series) -> dict:
    try:
        sig = det.detect_bubble("_local_", include_fundamentals=False)
        return {"crash_prob": float(sig.crash_probability), "regime": sig.regime,
                "confidence": float(sig.confidence)}
    except Exception as e:
        return {"crash_prob": np.nan, "regime": f"err:{str(e)[:40]}", "confidence": np.nan}


def live(tickers: list[str]) -> None:
    today = dt.date.today()
    out = BASE / "outputs" / str(today) / "dsi_lppl_gauge"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in tickers:
        closes = warp_io.load_close(t).astype(float)
        lp = np.log(closes.values)
        ends, strengths = dsi_windows(lp)
        now_s = float(strengths[-1])
        z = (now_s - strengths.mean()) / max(strengths.std(), 1e-9)
        det = BubbleDetector(lookback_days=252)
        det._get_price_data = lambda _t, c=closes: c
        l = lppl_at(det, closes)
        disagree = l["crash_prob"] >= 0.5 and z < 0
        consensus = l["crash_prob"] >= 0.5 and z >= 0
        flag = "CURVATURE-ONLY" if disagree else ("CONSENSUS" if consensus else "calm")
        rows.append({"ticker": t, "date": str(today), "lppl_crash_prob": round(l["crash_prob"], 3),
                     "lppl_regime": l["regime"], "dsi_now": round(now_s, 4),
                     "dsi_z": round(float(z), 2), "verdict": flag})
    df = pd.DataFrame(rows)
    df.to_csv(out / "gauge_live.csv", index=False)
    md = [f"# DSI x LPPL gauge {today}", ""] + [
        f"- **{r['ticker']}**: LPPL {r['lppl_crash_prob']} ({r['lppl_regime']}) | "
        f"DSI {r['dsi_now']} (z {r['dsi_z']}) → **{r['verdict']}**" for r in rows]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def backtest(tickers: list[str]) -> None:
    today = dt.date.today()
    out = BASE / "outputs" / str(today) / "dsi_lppl_gauge" / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    spy = np.log(warp_io.load_close("SPY").astype(float).values)
    summary_rows = []
    for t in tickers:
        closes = warp_io.load_close(t).astype(float)
        dates = closes.index
        lp = np.log(closes.values)
        ends, strengths = dsi_windows(lp)
        det = BubbleDetector(lookback_days=252)
        recs = []
        for k in range(300, len(lp), 15):
            csub = closes.iloc[:k]
            det._get_price_data = lambda _t, c=csub: c
            l = lppl_at(det, csub)
            j = int(np.searchsorted(ends, k - 1, side="right")) - 1
            if j < 8:
                continue
            hist = strengths[max(0, j - 40):j + 1]
            z = (strengths[j] - hist.mean()) / max(hist.std(), 1e-9)
            fr10 = lp[k + 10] - lp[k] if k + 10 < len(lp) else np.nan
            fr21 = lp[k + 21] - lp[k] if k + 21 < len(lp) else np.nan
            sr10 = spy[k + 10] - spy[k] if k + 10 < len(spy) else np.nan
            sr21 = spy[k + 21] - spy[k] if k + 21 < len(spy) else np.nan
            recs.append({"date": str(dates[k]), "lppl": l["crash_prob"],
                         "dsi_z": float(z),
                         "fwd_excess_10d": fr10 - sr10,
                         "fwd_excess_21d": fr21 - sr21})
        df = pd.DataFrame(recs)
        df.to_csv(out / f"{t}.csv", index=False)
        hot = df[df.lppl >= 0.5]
        dis = hot[hot.dsi_z < 0]
        cons = hot[hot.dsi_z >= 0]
        summary_rows.append({
            "ticker": t, "n_windows": len(df), "n_hot": len(hot),
            "n_disagree": len(dis), "n_consensus": len(cons),
            "fwd10_disagree": round(float(dis.fwd_excess_10d.mean()), 4) if len(dis) else None,
            "fwd10_consensus": round(float(cons.fwd_excess_10d.mean()), 4) if len(cons) else None,
            "fwd10_hot_all": round(float(hot.fwd_excess_10d.mean()), 4) if len(hot) else None,
        })
        print(f"{t}: hot={len(hot)} disagree={len(dis)} consensus={len(cons)}", flush=True)
    md = ["# DSI x LPPL disagreement backtest", ""]
    for r in summary_rows:
        md.append(f"**{r['ticker']}** windows {r['n_windows']} hot {r['n_hot']} "
                  f"(disagree {r['n_disagree']} / consensus {r['n_consensus']})")
        md.append(f"  - mean 10d fwd excess: hot-all {r['fwd10_hot_all']} | "
                  f"disagree {r['fwd10_disagree']} | consensus {r['fwd10_consensus']}")
        md.append("")
    (out.parent / "backtest_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("WROTE", out.parent / "backtest_summary.md")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    bt = "--backtest" in args
    tickers = [a.upper() for a in args if not a.startswith("--")] or DEFAULT
    (backtest if bt else live)(tickers)
