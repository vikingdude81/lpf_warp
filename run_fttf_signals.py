"""FTTF-derived market signals (follow-up to run_fttf_market findings).

Findings this builds on:
  F1 no global LINEAR spectral repair beats naive  -> test NONLINEAR/transfer repair
  F2 memory concentrates in low band              -> track band-memory profile over time
  F3 coarse band energy does not flag LPPL names  -> LPPL structure is log-periodic,
     it lives in LOG-time; test with a Mellin (log-frequency) transform

Signals:
  A) DSI  : discrete-scale-invariance strength. Rolling 126d window, y=detrended
            log-price vs x=log(t+1); FFT in x. dsi_strength = max peak power
            (bins 4..40) / total power; implied scale ratio lambda = exp(2*pi/w*).
            Orthogonal confirmation of LPPL crash probability on the options desk.
  B) BMP  : band-memory profile. Rolling naive band-damage errors (F2 basis).
            low_mem = err_low (trend/curvature energy); mid_trend = slope of
            err_mid over time (rising mid-band memory = oscillatory structure
            assembling); collapse_flag = low_mem drops >1.5 sd below its own mean.
  C) NTG  : nonlinear transfer gap. Dictionary patch repair: to repair a damaged
            band in window w, find train windows whose OBSERVED spectrum matches
            w's observed part best, graft their damaged-band content, compare
            error vs the best linear map (ridge) and naive.
            NTG > 0  => market memory is instance-transferable (holographic claim
            operative); NTG <= 0 => F1 extends to nearest-neighbour transfer too.

Usage: python run_fttf_signals.py [TICKERS]   (default MU SMH NVDA SPY QQQ IWM)
Writes outputs/YYYY-MM-DD/fttf_signals/report.md + per-ticker json
"""
from __future__ import annotations
import sys, json, datetime as dt
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path[:0] = [str(BASE), str(BASE / "shims")]

import numpy as np
import warp_io
from run_fttf_market import damage_band, windows, rel_err, ridge_repair, N

DEFAULT = ["MU", "SMH", "NVDA", "SPY", "QQQ", "IWM"]
MELLIN_WIN = 126
MELLIN_STRIDE = 5


def dsi_series(lp: np.ndarray) -> dict:
    """Rolling DSI via direct log-frequency scan (FFT at 126 bins cannot
    resolve lambda~1.05; scan lambda grid with Goertzel-style DFT in log-time)."""
    strengths, best_lams = [], []
    lams = np.linspace(1.02, 1.5, 96)
    for i in range(0, len(lp) - MELLIN_WIN + 1, MELLIN_STRIDE):
        y = lp[i:i + MELLIN_WIN].astype(float)
        x = np.log(np.arange(1, MELLIN_WIN + 1))
        c = np.polyfit(x, y, 1)
        yr = y - np.polyval(c, x)
        yr = yr - yr.mean()
        yr[0] = 0.0  # kill end-effect spike
        var = float(np.sum(yr ** 2))
        best_p, best_l = 0.0, 1.0
        for lam in lams:
            w = np.log(lam)
            # only positive-frequency projection; real signal => cos/sin power
            pc = float(np.sum(yr * np.cos(w * x)))
            ps = float(np.sum(yr * np.sin(w * x)))
            p = (pc * pc + ps * ps) / MELLIN_WIN
            if p > best_p:
                best_p, best_l = p, float(lam)
        strengths.append(best_p / max(var, 1e-12) * 2)  # normalized cos power share
        best_lams.append(best_l)
    s = np.array(strengths)
    return {"dsi_now": round(float(s[-1]), 3), "dsi_mean": round(float(s.mean()), 3),
            "dsi_z_now": round(float((s[-1] - s.mean()) / max(s.std(), 1e-9)), 2),
            "lambda_now": round(float(best_lams[-1]), 3),
            "lambda_mode": round(float(np.median(best_lams)), 3), "windows": len(s)}


def band_mem_profile(lp: np.ndarray) -> dict:
    ws = windows(lp)
    errs = {"low": [], "mid": [], "high": []}
    for w in ws:
        f = np.fft.fft(w)
        for b in errs:
            naive = np.fft.ifft(damage_band(f, b)).real
            errs[b].append(rel_err(naive, w))
    lo = np.array(errs["low"]); mid = np.array(errs["mid"])
    t = np.arange(len(mid))
    mid_slope = float(np.polyfit(t, mid, 1)[0]) if len(mid) > 8 else 0.0
    collapse = bool(len(lo) > 20 and (lo[-1] - lo[:-1].mean()) / lo[:-1].std() < -1.5)
    return {"low_mem": round(float(lo[-1]), 3), "mid_mem": round(float(mid[-1]), 4),
            "mid_slope_per_win": round(mid_slope, 6), "low_collapse_flag": collapse}


def transfer_repair(lp: np.ndarray) -> dict:
    """Signal C: dictionary patch repair vs linear ridge vs naive, per band."""
    ws = windows(lp)
    if len(ws) < 20:
        return {"error": f"only {len(ws)} windows"}
    split = int(len(ws) * 0.7)
    train, test = ws[:split], ws[split:]
    out = {}
    for band in ("low", "mid", "high"):
        tf = [np.fft.fft(w) for w in train]
        W, _ = ridge_repair(train, band)
        e_n, e_r, e_t = [], [], []
        for w in test:
            f = np.fft.fft(w)
            dm = damage_band(f, band)
            obs = np.where(dm != 0, np.abs(dm), 0.0)
            # naive
            e_n.append(rel_err(np.fft.ifft(dm).real, w))
            # linear ridge
            vec = np.concatenate([dm.real, dm.imag]) @ W.T
            lin = np.fft.ifft(vec[:len(f)] + 1j * vec[len(f):]).real
            e_r.append(rel_err(lin, w))
            # transfer: nearest train windows by observed-bin spectrum
            sims = [float(np.dot(obs, np.where(dm != 0, np.abs(g), 0.0))) for g in tf]
            order = np.argsort(sims)[-5:][::-1]
            wts = np.array([max(sims[k], 0) for k in order])
            wts = wts / max(wts.sum(), 1e-12)
            fixed = dm.copy()
            for k, wt in zip(order, wts):
                sel = (dm == 0) & (tf[k] != 0)
                fixed[sel] += wt * tf[k][sel]
            e_t.append(rel_err(np.fft.ifft(fixed).real, w))
        out[band] = {"naive": round(float(np.mean(e_n)), 4),
                     "linear": round(float(np.mean(e_r)), 5),
                     "transfer": round(float(np.mean(e_t)), 5),
                     "NTG": round(float(np.mean(e_r) - np.mean(e_t)), 5)}
    return out


def probe(t: str) -> dict:
    close = warp_io.load_close(t)
    lp = np.log(close.astype(float))
    res = {"ticker": t, "dsi": dsi_series(lp), "bmp": band_mem_profile(lp)}
    try:
        res["ntg"] = transfer_repair(lp)
    except Exception as e:
        res["ntg"] = {"error": str(e)[:150]}
    return res


def main() -> None:
    tickers = [a.upper() for a in sys.argv[1:]] or DEFAULT
    today = dt.date.today()
    out = BASE / "outputs" / str(today) / "fttf_signals"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in tickers:
        try:
            r = probe(t)
        except Exception as e:
            r = {"ticker": t, "error": str(e)[:200]}
        rows.append(r)
        (out / f"{t}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    md = [f"# FTTF signal battery {today}", ""]
    for r in rows:
        if "error" in r:
            md.append(f"- {r['ticker']}: ERROR {r['error']}")
            continue
        md.append(f"**{r['ticker']}**")
        d = r["dsi"]
        md.append(f"  - DSI: now {d['dsi_now']} (mean {d['dsi_mean']}, z {d['dsi_z_now']}), "
                  f"scale ratio λ≈{d['lambda_now']}")
        b = r["bmp"]
        md.append(f"  - BMP: low-mem {b['low_mem']}, mid-mem {b['mid_mem']} "
                  f"(slope/win {b['mid_slope_per_win']}), collapse={b['low_collapse_flag']}")
        if "error" in r.get("ntg", {}):
            md.append(f"  - NTG: {r['ntg']['error']}")
        else:
            for band, v in r["ntg"].items():
                md.append(f"  - NTG {band}: naive {v['naive']} / linear {v['linear']} / "
                          f"transfer {v['transfer']} → NTG {v['NTG']}")
        md.append("")
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"WROTE {out / 'report.md'}")


if __name__ == "__main__":
    main()
