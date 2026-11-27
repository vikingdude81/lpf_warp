"""Chaos-track experiments: recurrence networks + multi-dim / cross RQA.

Single-series recurrence networks (REC/DET/LAM-style graph metrics via
analyze_recurrence_networks_rolling) and pairwise joint/cross RQA between
sector anchor and member (SMH vs MU/NVDA/AMD) -- the history-bearing decay
axis: laminarity/determinism decay marks attractor→repeller transitions.

Usage: python run_chaos_scan.py [TICKERS...]   (default SPY SMH MU NVDA AMD)
Writes outputs/YYYY-MM-DD/chaos_scan/{report.md,recurrence_*.csv,rqa_*.csv}
"""
from __future__ import annotations
import sys, json, datetime as dt
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path[:0] = [str(BASE), str(BASE / "networks"), str(BASE / "shims")]

import numpy as np
import pandas as pd
import warp_io
from recurrence_networks import analyze_recurrence_networks_rolling
from multidim_rqa_networks import (
    analyze_multidim_rqa_rolling,
)

DEFAULT = ["SPY", "SMH", "MU", "NVDA", "AMD"]
PAIRS = [("SMH", "MU"), ("SMH", "NVDA"), ("SMH", "AMD"), ("SPY", "QQQ" if False else "SMH")]


def safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:
        import traceback; traceback.print_exc()
        return {"error": str(e)[:200]}


def main() -> None:
    tickers = [a.upper() for a in sys.argv[1:]] or DEFAULT
    today = dt.date.today()
    out = BASE / "outputs" / str(today) / "chaos_scan"
    out.mkdir(parents=True, exist_ok=True)

    closes = pd.DataFrame({t: warp_io.load_close(t) for t in tickers}).dropna()
    rets = closes.pct_change().dropna()
    md = [f"# Chaos scan — recurrence + RQA {today}", ""]

    # --- single-series rolling recurrence networks ---
    for t in tickers:
        res = safe(analyze_recurrence_networks_rolling, rets[t],
                   1, 3, window=120, step=10, method="epsilon")
        if isinstance(res, dict) and "error" in res:
            md.append(f"- recurrence {t}: ERROR {res['error']}")
            continue
        try:
            df = res
            if df is None or not len(df):
                md.append(f"- recurrence {t}: no metrics returned")
                continue
            df.to_csv(out / f"recurrence_{t}.csv", index=False)
            num = df.select_dtypes(include=[np.number])
            last = num.iloc[-1].to_dict()
            first = num.iloc[0].to_dict()
            keys = [c for c in num.columns if c.lower() not in ("date", "window_start", "window_end")][:6]
            md.append(f"- **recurrence {t}** ({len(df)} windows): " + "; ".join(
                f"{k} {float(first.get(k, float('nan'))):.3f}→{float(last.get(k, float('nan'))):.3f}"
                for k in keys))
        except Exception as e:
            md.append(f"- recurrence {t}: postprocess error {str(e)[:150]}")

    # --- pairwise cross/joint RQA (anchor vs member) ---
    names = sorted({p for pair in PAIRS for p in pair if p in rets})
    series_dict = {t: rets[t] for t in names}
    rqa = safe(analyze_multidim_rqa_rolling, series_dict,
               {t: 1 for t in names}, {t: 3 for t in names},
               window=120, step=15, epsilon=0.1)
    if isinstance(rqa, dict) and "error" in rqa:
        md.append(f"- multidim RQA: ERROR {rqa['error']}")
    else:
        try:
            (out / "rqa_rolling.json").write_text(json.dumps(
                rqa, indent=2, default=str), encoding="utf-8")
            md.append(f"- multidim RQA: wrote rqa_rolling.json "
                      f"(keys: {list(rqa)[:6]})")
        except Exception as e:
            md.append(f"- multidim RQA: persist error {str(e)[:150]}")

    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"WROTE {out / 'report.md'}")


if __name__ == "__main__":
    main()
