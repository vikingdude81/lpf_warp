"""FTTF applied to real market memory: where does a price series store itself?

Per ticker: sliding 128d windows of (centered) log-price. For each frequency
band (low 1-25% / mid 25-75% / high 75-100% of positive spectrum) zero a 30%
slice (conjugate-symmetric, as in multi_scale_fourier_memory), then reconstruct:

  naive  : IFFT of the damaged spectrum (their baseline)
  ridge  : learned complex-linear repair filter (Tikhonov map damaged->full
           spectrum, fit on train windows) -- tractable stand-in for the
           evolved agent's repair operator

band_importance = ridge relative error (high = that band carries irrecoverable
memory). LPPL link: bubble series should show mid-band energy concentration
(log-periodic oscillations = discrete log-frequency bands).

Usage: python run_fttf_market.py [TICKERS...]   (default MU SMH NVDA SPY DIA IWM)
Writes outputs/YYYY-MM-DD/fttf_market/report.md + per-ticker json
"""
from __future__ import annotations
import sys, json, datetime as dt
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path[:0] = [str(BASE), str(BASE / "shims")]

import numpy as np
import warp_io

DEFAULT = ["MU", "SMH", "NVDA", "SPY", "DIA", "IWM"]
N = 128
STRIDE = 8
BANDS = {
    "low":  (1, N // 8),          # 1..16 of positive spectrum
    "mid":  (N // 4, 3 * N // 4), # 32..96
    "high": (3 * N // 4, N // 2), # 96..64 -> handled as (96,63) below
}


def damage_band(fft: np.ndarray, band: str, frac: float = 0.3) -> np.ndarray:
    d = fft.copy()
    if band == "low":
        s, e = 1, int((N // 2) * 0.25 * frac) + 1
    elif band == "mid":
        s = N // 4
        e = s + int((N // 2 - N // 4) * 2 * frac)
    else:  # high
        s = (3 * N) // 8
        e = N // 2
    d[s:e] = 0.0
    d[N - e:N - s] = 0.0  # conjugate mirror
    return d


def windows(series: np.ndarray) -> list[np.ndarray]:
    out = []
    for i in range(0, len(series) - N + 1, STRIDE):
        w = series[i:i + N].astype(float)
        out.append(w - w.mean())
    return out


def ridge_repair(train: list[np.ndarray], band: str):
    """Fit complex-linear repair map damaged->full; pick lam by inner split."""
    inner = max(len(train) // 4, 3)
    fit_w, val_w = train[:-inner], train[-inner:]

    def make(W, lam):
        X, Y = [], []
        for w in fit_w:
            f = np.fft.fft(w)
            dm = damage_band(f, band)
            X.append(np.concatenate([dm.real, dm.imag]))
            Y.append(np.concatenate([f.real, f.imag]))
        X, Y = np.array(X), np.array(Y)
        lam_eff = lam * np.trace(X.T @ X) / X.shape[1]
        return np.linalg.solve(X.T @ X + lam_eff * np.eye(X.shape[1]), X.T @ Y)

    best_lam, best_err, W = 1e-3, np.inf, None
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        Wl = make(None, lam)
        errs = []
        for w in val_w:
            f = np.fft.fft(w)
            dm = damage_band(f, band)
            vec = np.concatenate([dm.real, dm.imag]) @ Wl.T
            rec = np.fft.ifft(vec[:len(f)] + 1j * vec[len(f):]).real
            errs.append(rel_err(rec, w))
        if np.mean(errs) < best_err:
            best_lam, best_err, W = lam, float(np.mean(errs)), Wl
    # refit on full train with chosen lam
    X, Y = [], []
    for w in train:
        f = np.fft.fft(w)
        dm = damage_band(f, band)
        X.append(np.concatenate([dm.real, dm.imag]))
        Y.append(np.concatenate([f.real, f.imag]))
    X, Y = np.array(X), np.array(Y)
    lam_eff = best_lam * np.trace(X.T @ X) / X.shape[1]
    W = np.linalg.solve(X.T @ X + lam_eff * np.eye(X.shape[1]), X.T @ Y)
    return W, best_lam


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum((a - b) ** 2) / max(np.sum(b ** 2), 1e-12))


def probe(ticker: str) -> dict:
    close = warp_io.load_close(ticker)
    lp = np.log(close.astype(float))
    ws = windows(lp)
    if len(ws) < 12:
        return {"ticker": ticker, "error": f"only {len(ws)} windows"}
    split = int(len(ws) * 0.7)
    train, test = ws[:split], ws[split:]
    res = {"ticker": ticker, "windows": len(ws), "bands": {}}
    for band in ("low", "mid", "high"):
        W, lam_used = ridge_repair(train, band)
        errs_n, errs_r = [], []
        for w in test:
            f = np.fft.fft(w)
            dmg = damage_band(f, band)
            naive = np.fft.ifft(dmg).real
            vec = np.concatenate([dmg.real, dmg.imag]) @ W.T
            fixed = np.fft.ifft(vec[:len(f)] + 1j * vec[len(f):]).real
            errs_n.append(rel_err(naive, w))
            errs_r.append(rel_err(fixed, w))
        res["bands"][band] = {
            "naive_rel_err": round(float(np.mean(errs_n)), 4),
            "ridge_rel_err": round(float(np.mean(errs_r)), 6),
            "repair_gain": round(float(np.mean(errs_n) - np.mean(errs_r)), 4),
        }
    # spectral band energy (memory localization) over full series
    f = np.fft.fft(np.concatenate(ws[:40]))
    e = np.abs(f[:len(f) // 2]) ** 2
    e = e[1:]
    res["band_energy_frac"] = {
        "low": round(float(e[:len(e) // 4].sum() / e.sum()), 3),
        "mid": round(float(e[len(e) // 4:3 * len(e) // 4].sum() / e.sum()), 3),
        "high": round(float(e[3 * len(e) // 4:].sum() / e.sum()), 3),
    }
    return res


def main() -> None:
    tickers = [a.upper() for a in sys.argv[1:]] or DEFAULT
    today = dt.date.today()
    out = BASE / "outputs" / str(today) / "fttf_market"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in tickers:
        try:
            r = probe(t)
        except Exception as e:
            import traceback; traceback.print_exc()
            r = {"ticker": t, "error": str(e)[:200]}
        rows.append(r)
        (out / f"{t}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    md = [f"# FTTF market band-memory probe {today}", ""]
    for r in rows:
        if "error" in r:
            md.append(f"- {r['ticker']}: ERROR {r['error']}")
            continue
        md.append(f"**{r['ticker']}** ({r['windows']} windows) — band energy "
                  f"{json.dumps(r['band_energy_frac'])}")
        for b, v in r["bands"].items():
            md.append(f"  - {b}: naive {v['naive_rel_err']} → ridge {v['ridge_rel_err']}"
                      f" (repair gain {v['repair_gain']})")
        md.append("")
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"WROTE {out / 'report.md'}")


if __name__ == "__main__":
    main()
