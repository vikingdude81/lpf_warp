"""Options desk driver — SABR + LPPL bubble + put-spread candidates + Kelly sizing.

Run from E:/lpf_warp with the lpf_pipeline venv:
    python run_options_desk.py MU SMH ...
Outputs: E:/lpf_warp/outputs/<YYYY-MM-DD>/options_desk/
"""
from __future__ import annotations
import json
import math
import sys
import datetime as dt
from pathlib import Path

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "options"))
sys.path.insert(0, str(BASE / "shims"))

import numpy as np
import pandas as pd
from scipy.stats import norm

import warp_io
from sabr_model import SABRModel, analyze_volatility_skew
from bubble_detector import BubbleDetector
from kelly_position_sizer import KellyPositionSizer


def n_d2(S, K, T, sigma):
    if T <= 0 or sigma <= 0:
        return 0.0
    return (math.log(S / K) - 0.5 * sigma * sigma * T) / (sigma * math.sqrt(T))


def analyze_ticker(ticker: str, out_dir: Path) -> dict:
    rep: dict = {"ticker": ticker}
    S = warp_io.spot(ticker)
    rep["spot"] = S
    chain = warp_io.options_chain(ticker)
    if chain.empty:
        rep["error"] = "no chain"
        return rep
    today = dt.date.today()
    chain = chain.assign(dte=chain.expiry.map(lambda e: (e - today).days))
    win = chain[(chain.dte >= 21) & (chain.dte <= 75)
                & (chain.strike >= 0.75 * S) & (chain.strike <= 1.35 * S)
                & (chain.iv < 1.5) & (chain.oi >= 20)]

    # ---- SABR per expiry (unit-scaled: alpha ~ F^(1-beta), so scale F,K by spot) ----
    sabr_rows = []
    model = SABRModel(beta=0.7, use_scaled_shifted=False)
    best = None
    for exp, grp in win.groupby("expiry"):
        odf = pd.DataFrame({
            "strike": (grp.strike / S).values,
            "impliedVolatility": grp.iv.values,
        })
        T = warp_io.time_to_expiry_years(exp, today)
        try:
            p = model.calibrate(odf, forward=1.0, time_to_expiry=T)
            skew = analyze_volatility_skew(p)
            row = {"expiry": str(exp), "T": round(T, 4),
                   "alpha": p.get("alpha"), "rho": p.get("rho"), "nu": p.get("nu"),
                   "rmse": p.get("rmse"),
                   "skew_interpretation": skew.get("skew_regime") or skew.get("interpretation")}
            sabr_rows.append(row)
            if best is None or (p.get("rmse", 9e9) < best.get("rmse", 9e9)):
                best = row
        except Exception as e:  # calibration failure
            sabr_rows.append({"expiry": str(exp), "error": str(e)[:120]})
    rep["sabr"] = sabr_rows

    # mispricing: market IV vs SABR IV at OI-heavy strikes
    mispr = []
    if best:
        exp = dt.date.fromisoformat(best["expiry"])
        T = warp_io.time_to_expiry_years(exp, today)
        grp = win[win.expiry == exp]
        for _, o in grp[grp.oi >= 100].iterrows():
            try:
                s_iv = model.sabr_implied_volatility(1.0, o.strike / S, T)
                mispr.append({"strike": o.strike, "kind": o.kind, "market_iv": o.iv,
                              "sabr_iv": round(float(s_iv), 4),
                              "diff": round(o.iv - float(s_iv), 4), "oi": o.oi})
            except Exception:
                pass
    mispr.sort(key=lambda r: abs(r["diff"]), reverse=True)
    rep["top_sabr_mispricings"] = mispr[:10]

    # ---- LPPL bubble on daily closes ----
    try:
        det = BubbleDetector(lookback_days=252)
        det._get_price_data = lambda t: warp_io.load_close(t)  # local cache, no yfinance
        sig = det.detect_bubble(ticker, include_fundamentals=False)
        rep["bubble"] = {"regime": sig.regime, "is_bubble": sig.is_bubble,
                         "crash_prob": round(sig.crash_probability, 4),
                         "confidence": round(sig.confidence, 4),
                         "critical_time": str(sig.critical_time) if sig.critical_time else None,
                         "recommendation": sig.recommendation}
    except Exception as e:
        rep["bubble"] = {"error": str(e)[:200]}

    # ---- put debit spread candidates (defined-risk hedge) ----
    puts = win[(win.kind == "put") & (win.oi >= 50)]
    atm_iv = float(np.median(puts.iv)) if not puts.empty else 0.3
    cands = []
    for exp, grp in puts.groupby("expiry"):
        T = warp_io.time_to_expiry_years(exp, today)
        longs = grp[(grp.strike >= 0.88 * S) & (grp.strike <= 0.99 * S)]
        for _, lo in longs.iterrows():
            shorts = grp[(grp.strike <= lo.strike - 0.03 * S) & (grp.strike >= lo.strike - 0.08 * S)]
            if shorts.empty:
                continue
            sh = shorts.iloc[(shorts.strike - (lo.strike - 0.05 * S)).abs().argsort().iloc[0]]
            debit = lo.mid - sh.mid
            width = lo.strike - sh.strike
            if debit <= 0 or debit >= width * 0.95:
                continue
            max_loss = (lo.strike - sh.strike) - debit
            p_hedge = float(norm.cdf(-n_d2(S, lo.strike, T, atm_iv)))  # P below long strike
            cands.append({"expiry": str(exp), "dte": int((exp - today).days),
                          "long": lo.strike, "short": sh.strike,
                          "debit": round(debit, 2), "max_loss": round(max_loss, 2),
                          "max_gain": round(lo.strike - sh.strike - debit, 2),
                          "breakeven": round(lo.strike - debit, 2),
                          "P_below_long_est": round(p_hedge, 3)})
    cands.sort(key=lambda c: c["debit"] / max(c["max_loss"], 1e-9), reverse=True)
    rep["put_spreads"] = cands[:8]

    # ---- DSI cross-veto (FTTF gauge, 2026-11-26 backtest: disagree episodes
    # underperformed consensus 4/4 tickers; DAMPEN only, never BLOCK) ----
    try:
        from run_dsi_lppl_gauge import dsi_windows
        _lp = np.log(warp_io.load_close(ticker).astype(float).values)
        _ends, _st = dsi_windows(_lp)
        _z = float((_st[-1] - _st.mean()) / max(_st.std(), 1e-9))
        _b = rep.get("bubble", {})
        if _b.get("crash_prob", 0) >= 0.5 and _z < 0:
            rep["bubble_veto"] = {"verdict": "CURVATURE-ONLY", "dsi_z": round(_z, 2),
                                  "effect": "kelly sizing dampened 0.5x"}
    except Exception as e:
        rep["bubble_veto"] = {"error": str(e)[:120]}

    # ---- Kelly sizing on best candidate (capital placeholder) ----
    if cands:
        c = cands[0]
        try:
            _cap = 5_000 if "bubble_veto" in rep and rep["bubble_veto"].get("verdict") else 10_000
            sizer = KellyPositionSizer(total_capital=_cap, safety_fraction=0.5,
                                       max_position_pct=0.10)
            # success prob for a protective put spread = P(stock below long strike)
            k = sizer.size_debit_spread(ticker, S, c["long"], c["short"],
                                        c["debit"], c["P_below_long_est"])
            rep["kelly_best_spread"] = k
        except Exception as e:
            rep["kelly_best_spread"] = {"error": str(e)[:200]}

    (out_dir / f"{ticker}.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    return rep


def main():
    tickers = sys.argv[1:] or ["MU"]
    out_dir = BASE / "outputs" / dt.date.today().isoformat() / "options_desk"
    out_dir.mkdir(parents=True, exist_ok=True)
    md = ["# Options desk — " + dt.date.today().isoformat(), ""]
    for t in tickers:
        print("== analyzing", t)
        try:
            r = analyze_ticker(t, out_dir)
            b = r.get("bubble", {})
            md.append(f"## {t} (spot {r.get('spot')})")
            md.append(f"- Bubble regime: **{b.get('regime')}** crash_prob={b.get('crash_prob')} conf={b.get('confidence')}")
            v = r.get("bubble_veto", {})
            if v.get("verdict"):
                md.append(f"- DSI veto: **{v['verdict']}** (dsi_z {v['dsi_z']}) — {v['effect']}")
            if r.get("sabr"):
                best = next((s for s in r["sabr"] if "alpha" in s), None)
                if best:
                    md.append(f"- SABR {best['expiry']}: alpha={best.get('alpha'):.4f} rho={best.get('rho'):.3f} nu={best.get('nu'):.3f} rmse={best.get('rmse'):.4f}")
            for m in r.get("top_sabr_mispricings", [])[:5]:
                md.append(f"- Mispricing {m['kind']} {m['strike']}: mkt {m['market_iv']:.3f} vs SABR {m['sabr_iv']:.3f} (Δ{m['diff']:+.3f}, OI {m['oi']})")
            for c in r.get("put_spreads", [])[:3]:
                md.append(f"- Put spread {c['expiry']} {c['long']}/{c['short']}: debit {c['debit']} maxloss {c['max_loss']} P(hedge)~{c['P_below_long_est']}")
            if isinstance(r.get("kelly_best_spread"), dict) and "error" not in r["kelly_best_spread"]:
                md.append(f"- Kelly sizing: {json.dumps(r['kelly_best_spread'], default=str)[:400]}")
            md.append("")
        except Exception as e:
            import traceback
            traceback.print_exc()
            md.append(f"## {t}\n- ERROR: {e}\n")
            print("ERROR", t, e)
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("WROTE", out_dir / "report.md")


if __name__ == "__main__":
    main()
