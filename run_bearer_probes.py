"""Bearer-track probes: active inference over daily returns.

StockBeliefTracker (Kalman-style belief about momentum) yields per-day
Shannon surprise, KL divergence and Free Energy -- the L4 governance axis:
regime transitions show up as surprise spikes the belief state cannot absorb.

Usage: python run_bearer_probes.py [TICKERS...]   (default SPY QQQ SMH MU NVDA AMD)
Writes outputs/YYYY-MM-DD/bearer_probes/{report.md,ticker.json}
"""
from __future__ import annotations
import sys, json, datetime as dt
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path[:0] = [str(BASE), str(BASE / "networks"), str(BASE / "shims")]

import numpy as np
import pandas as pd
import warp_io
from active_inference_lib import StockBeliefTracker

DEFAULT = ["SPY", "QQQ", "SMH", "MU", "NVDA", "AMD"]


def probe(ticker: str, lookback: int = 504) -> dict:
    closes = warp_io.load_close(ticker).tail(lookback + 1)
    import numpy as _np
    rets = _np.log(closes).diff().dropna()
    tr = StockBeliefTracker()
    for r in rets.values.tolist():
        tr.process_observation(float(r))
    h = tr.history
    surp = pd.Series(h["shannon_surprise"], index=rets.index)
    free = pd.Series(h["free_energy"], index=rets.index)
    kl = pd.Series(h["kl_divergence"], index=rets.index)
    mean, sd = float(surp.mean()), float(surp.std())
    tail = surp.tail(21)
    spikes = [
        {"date": str(d.date()), "surprise": round(float(v), 3),
         "z": round((float(v) - mean) / sd, 2)}
        for d, v in tail.items() if (float(v) - mean) / sd > 2.0
    ]
    recent_z = [round((float(v) - mean) / sd, 2) for v in surp.tail(10)]
    return {
        "ticker": ticker,
        "belief_mu_now": round(float(tr.mu), 5),
        "belief_sigma_now": round(float(tr.sigma), 5),
        "surprise_mean": round(mean, 3), "surprise_std": round(sd, 3),
        "last_surprise": round(float(surp.iloc[-1]), 3),
        "last10_z": recent_z,
        "spikes_21d": spikes,
        "free_energy_last": round(float(free.iloc[-1]), 3),
        "free_energy_slope_21d": round(float(np.polyfit(
            np.arange(21), free.tail(21).values, 1)[0]), 5),
        "kl_mean": round(float(kl.mean()), 4),
    }


def main() -> None:
    tickers = [a.upper() for a in sys.argv[1:]] or DEFAULT
    today = dt.date.today()
    out_dir = BASE / "outputs" / str(today) / "bearer_probes"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in tickers:
        try:
            r = probe(t)
        except Exception as e:
            import traceback; traceback.print_exc()
            r = {"ticker": t, "error": str(e)[:200]}
        rows.append(r)
        (out_dir / f"{t}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    md = [f"# Bearer probes — active inference {today}", ""]
    for r in rows:
        if "error" in r:
            md.append(f"- {r['ticker']}: ERROR {r['error']}")
            continue
        md.append(
            f"- **{r['ticker']}**: belief mu={r['belief_mu_now']} σ={r['belief_sigma_now']}; "
            f"surprise last={r['last_surprise']} (mean {r['surprise_mean']}); "
            f"FE_last={r['free_energy_last']} FE_slope21={r['free_energy_slope_21d']}; "
            f"spikes_21d={len(r['spikes_21d'])} {json.dumps(r['spikes_21d'][:3])}")
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"WROTE {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
