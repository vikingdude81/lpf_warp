"""Network scan — transfer entropy / mutual information + history-bearing graph dynamics.

Run from E:/lpf_warp with the lpf_pipeline venv:
    python run_network_scan.py SPY QQQ SMH MU NVDA AMD MSFT AAPL
Outputs: E:/lpf_warp/outputs/<date>/network_scan/
"""
from __future__ import annotations
import json
import sys
import datetime as dt
from pathlib import Path

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "networks"))

import numpy as np
import pandas as pd
import networkx as nx
import itertools

import warp_io
from advanced_networks import AdvancedNetworkAnalysis as AdvancedNetworks
from advanced_metrics import (compute_all_advanced_metrics, calculate_edge_stability,
                              calculate_centrality_momentum, calculate_spectral_properties)

DEFAULT_UNIVERSE = ["SPY", "QQQ", "IWM", "DIA", "SMH", "MU", "NVDA", "AMD", "MSFT", "AAPL", "TSLA", "XOM"]


def rolling_mst_edges(rets: pd.DataFrame, window: int = 60, step: int = 20) -> pd.DataFrame:
    rows = []
    dates = rets.index
    for start in range(0, len(dates) - window, step):
        seg = rets.iloc[start:start + window]
        corr = seg.corr()
        G = nx.complete_graph(corr.columns)
        for u, v in nx.complete_graph(corr.columns).edges():
            G[u][v]["weight"] = 1.0 - corr.loc[u, v]
        T = nx.minimum_spanning_tree(G)
        d = dates[start + window - 1].date()
        for u, v, data in T.edges(data=True):
            rows.append({"date": d, "u": u, "v": v, "distance": data["weight"]})
    return pd.DataFrame(rows)


def main():
    tickers = sys.argv[1:] or [t for t in DEFAULT_UNIVERSE if t in set(warp_io.list_tickers())]
    out_dir = BASE / "outputs" / dt.date.today().isoformat() / "network_scan"
    out_dir.mkdir(parents=True, exist_ok=True)

    closes = pd.DataFrame({t: warp_io.load_close(t) for t in tickers}).dropna()
    rets = closes.pct_change().dropna()

    # ---- TE + MI networks (permutation-significance; resume: reuse CSVs) ----
    te_f, mi_f = out_dir / "transfer_entropy_edges.csv", out_dir / "mutual_information_edges.csv"
    if te_f.exists() and mi_f.exists():
        te, mi = pd.read_csv(te_f), pd.read_csv(mi_f)
        print("reusing cached TE/MI edges")
    else:
        net = AdvancedNetworks(tickers, str(closes.index[0].date()), str(closes.index[-1].date()))
        net.prices = closes          # bypass yfinance load_data
        net.returns = rets
        te = net.build_transfer_entropy_network(max_lag=2)
        mi = net.build_mutual_information_network(significance_threshold=0.05)
        te.to_csv(te_f, index=False)
        mi.to_csv(mi_f, index=False)

    # ---- history-bearing graph dynamics on rolling MSTs ----
    mst_f = out_dir / "rolling_mst_edges.csv"
    if mst_f.exists():
        mst = pd.read_csv(mst_f, parse_dates=["date"])
        print("reusing cached rolling MST edges")
    else:
        mst = rolling_mst_edges(rets)
        mst.to_csv(mst_f, index=False)
    stability = calculate_edge_stability(mst)
    stability.to_csv(out_dir / "edge_stability.csv", index=False)

    # centrality snapshots (eigenvector on rolling corr graph)
    snaps = []
    window = 60
    dates = rets.index
    for start in range(0, len(dates) - window, 20):
        seg = rets.iloc[start:start + window]
        corr = seg.corr()
        G = nx.Graph()
        for u, v in itertools.combinations(corr.columns, 2):
            if corr.loc[u, v] > 0.15:
                G.add_edge(u, v, weight=abs(corr.loc[u, v]))
        if G.number_of_nodes() >= 3:
            try:
                cen = nx.eigenvector_centrality(G, max_iter=500)
            except Exception:
                cen = nx.pagerank(G)
            try:
                comms = {n: i for i, c in enumerate(nx.greedy_modularity_communities(G))
                         for n in c}
            except Exception:
                comms = {n: 0 for n in G.nodes}
            d = dates[start + window - 1].date()
            for t, c in cen.items():
                snaps.append({"ticker": t, "date": d, "eigenvector": c,
                              "community": comms.get(t, -1)})
    snap_df = pd.DataFrame(snaps)
    snap_df.to_csv(out_dir / "centrality_snapshots.csv", index=False)
    mom = calculate_centrality_momentum(snap_df, lookback=3)
    mom.to_csv(out_dir / "centrality_momentum.csv", index=False)

    # ---- full-period structural metrics ----
    corr_full = rets.corr()
    G = nx.Graph()
    for u, v in itertools.combinations(corr_full.columns, 2):
        if corr_full.loc[u, v] > 0.25:
            G.add_edge(u, v, weight=float(corr_full.loc[u, v]))
    vol = {t: float(rets[t].std() * np.sqrt(252)) for t in tickers if t in rets}
    node_metrics = snap_df
    results = compute_all_advanced_metrics(G, node_metrics, mst, volatility_dict=vol)
    summary = {"spectral": calculate_spectral_properties(corr_full),
               "nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
               "te_top": te.sort_values(te.columns[-1], ascending=False).head(10).to_dict("records") if len(te) else [],
               "mi_top": mi.head(10).to_dict("records") if len(mi) else [],
               "edge_stability_top": stability.sort_values("frequency", ascending=False).head(10).to_dict("records") if "frequency" in stability.columns else [],
               "momentum_top": mom.head(10).to_dict("records") if len(mom) else []}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    md = ["# Network scan — " + dt.date.today().isoformat(),
          f"universe: {', '.join(tickers)}", ""]
    sp = summary["spectral"]
    md.append(f"Spectral: largest eigenvalue {sp.get('largest_eigenvalue')} (market mode), "
              f"entropy {sp.get('spectral_entropy')}, top ratio {sp.get('top_eigenvalue_ratio')}")
    md.append(f"\nStable MST edges (frequency / {len(range(0, len(rets)-60, 20))} windows):")
    for r in summary["edge_stability_top"][:8]:
        md.append(f"- {r['u']}—{r['v']}: freq {r['frequency']}, mean dist {r.get('avg_distance'):.3f}")
    md.append("\nCentrality momentum (gaining/losing influence):")
    for r in summary["momentum_top"][:8]:
        md.append(f"- {r.get('ticker')}: momentum {r.get('centrality_momentum')}, current {r.get('current_centrality')}")
    md.append("\nTop transfer-entropy edges (source→target):")
    for r in summary["te_top"][:8]:
        md.append(f"- {r}")
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("WROTE", out_dir / "report.md")


if __name__ == "__main__":
    main()
