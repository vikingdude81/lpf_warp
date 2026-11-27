"""Warp probe — Russell curvature toolkit (Bakry-Émery, CDTW matcher, KK warp parameter).

Run from E:/lpf_warp with the lpf_pipeline venv:
    python run_warp_probe.py MU SPY
Outputs: E:/lpf_warp/outputs/<date>/warp/
"""
from __future__ import annotations
import json
import sys
import datetime as dt
from pathlib import Path

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "warp"))
sys.path.insert(0, str(BASE / "shims"))

import pandas as pd

import warp_io
from russell_bakry_emery_warp import BakryEmeryWarpAnalyzer
from russell_kk_tower_analyzer import KKTowerAnalyzer
from russell_cdtw_warp_matcher import detect_warp_pattern_similarity


def probe(ticker: str) -> dict:
    out: dict = {"ticker": ticker}
    df = warp_io.load_history(ticker).rename(columns=str.capitalize)
    recent = df.tail(500)

    try:
        be = BakryEmeryWarpAnalyzer(ticker, recent, m_dimension=1.0)
        be.calculate_weight_function(window=50)
        be.calculate_bakry_emery_ricci(window=50)
        be.weighted_null_energy_condition()
        be.detect_marginally_trapped_surfaces(threshold=0.01)
        be.stability_operator_eigenvalue(window=20)
        ricci = be.df
        _ric = ricci["Ric_f_m"].dropna() if "Ric_f_m" in ricci.columns else ricci.dropna().iloc[:, 0]
        out["bakry_emery"] = {
            "ricci_latest": float(_ric.iloc[-1]) if len(_ric) else None,
            "singularity_risk": be.singularity_formation_risk(),
            "null_energy_violation": float(be.df["Null_Energy_Violation"].iloc[-1]),
            "marginally_trapped": bool(be.df["Marginally_Trapped"].iloc[-1]),
            "stability_eigenvalue": float(be.df["Stability_Eigenvalue"].iloc[-1]),
        }
    except Exception as e:
        out["bakry_emery"] = {"error": str(e)[:250]}

    try:
        kk = KKTowerAnalyzer(ticker, timeframes=["1d"])
        wp = kk.calculate_warping_parameter(recent, window=50)
        if isinstance(wp, pd.Series) and len(wp.dropna()):
            out["kk_warp_parameter"] = {"latest": float(wp.dropna().iloc[-1]),
                                        "mean_20": float(wp.dropna().tail(20).mean())}
        else:
            out["kk_warp_parameter"] = str(wp)[:200]
    except Exception as e:
        out["kk_warp_parameter"] = {"error": str(e)[:250]}

    return out


def main():
    tickers = sys.argv[1:] or ["MU"]
    out_dir = BASE / "outputs" / dt.date.today().isoformat() / "warp"
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = {}
    for t in tickers:
        print("== warp probe", t)
        reports[t] = probe(t)

    # CDTW warp-pattern similarity of each ticker vs the first (or vs SPY)
    ref = "SPY" if "SPY" in set(warp_io.list_tickers()) and tickers[0] != "SPY" else (tickers[1] if len(tickers) > 1 else None)
    cdtw = []
    if ref:
        df_ref = warp_io.load_history(ref).tail(300).rename(columns=str.capitalize)
        for t in tickers:
            if t == ref:
                continue
            try:
                r = detect_warp_pattern_similarity(t, warp_io.load_history(t).tail(300).rename(columns=str.capitalize),
                                                   ref, df_ref, window=50, norm="L2_approx_8")
                cdtw.append({"ticker": t, "vs": ref, "similarity": str(r)[:300]})
            except Exception as e:
                cdtw.append({"ticker": t, "vs": ref, "error": str(e)[:200]})
    reports["cdtw"] = cdtw

    (out_dir / "warp_probe.json").write_text(json.dumps(reports, indent=2, default=str), encoding="utf-8")
    md = ["# Warp probe — " + dt.date.today().isoformat(), ""]
    for t in tickers:
        r = reports[t]
        md.append(f"## {t}")
        md.append(f"- Bakry–Émery: {json.dumps(r.get('bakry_emery'), default=str)[:500]}")
        md.append(f"- KK warp parameter: {json.dumps(r.get('kk_warp_parameter'), default=str)[:300]}")
    md.append("\n## CDTW warp-pattern similarity")
    for c in cdtw:
        md.append(f"- {c}")
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("WROTE", out_dir / "report.md")


if __name__ == "__main__":
    main()
