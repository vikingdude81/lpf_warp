# lpf_warp — Russell warp & recovery suite

Companion to `E:\lpf_pipeline`. Hosts the concept machinery that was lost when the Replit production apps (RUSSELLS CONCEPTS, GRAPH CHAOS AI, PSR THEORY AI, CC SABR AI 2.0, FTTF fournier) were migrated local-only. Provenance + full analysis: `E:\replit_audit\CROSSREF_LPF_2026-11-26.md` and `E:\replit_audit\MASTER_AUDIT_2026-11-26.md`.

Islands:
- `networks/` — history-bearing edge machinery: transfer entropy + MI with permutation significance, recurrence networks + multidim RQA, deltalag-enhanced, conditional-edge/partial-correlation, graph dynamics (edge stability, centrality momentum, community persistence, percolation), active inference, multi-layer confidence voter.
- `warp/` — Russell physics probes: Kaluza-Klein tower analyzer, Bakry-Émery warp, CDTW warp matcher, shadow warp, nuclear engine, Hermite delta, quantum tunneling, strike recommender.
- `options/` — CC SABR desk core: SABR surface + mispricing, LPPL bubble detector + bubble-aware CC strategy, info-theoretic Kelly sizer, HeatNet + MDL pricers, gamma/delta risk tools, put-debit-spread hedge recommender.
- `research/` — FTTF Fourier/KK neuroevolution (JAX) + theory notes.

## Runners (live-tested 2026-11-26, use the lpf_pipeline venv from E:\lpf_warp)
```
E:\lpf_pipeline\.venv\Scripts\python.exe run_options_desk.py MU SMH
E:\lpf_pipeline\.venv\Scripts\python.exe run_network_scan.py SPY QQQ SMH MU NVDA AMD
E:\lpf_pipeline\.venv\Scripts\python.exe run_warp_probe.py MU SPY
E:\lpf_pipeline\.venv\Scripts\python.exe research/multi_scale_fourier_memory.py
E:\lpf_pipeline\.venv\Scripts\python.exe run_bearer_probes.py
E:\lpf_pipeline\.venv\Scripts\python.exe run_chaos_scan.py
E:\lpf_pipeline\.venv\Scripts\python.exe run_fttf_market.py MU SMH NVDA SPY QQQ IWM
X99 research lane: ~/research/lpf_warp_research + warpvenv (uv, JAX CPU);
pre-registered bearer experiment: research/run_fttf_bearer.py
```
Outputs land in date-stamped dirs (`outputs/YYYY-MM-DD/<island>/`). TE/MI/rolling-MST CSVs cached for resume.

## Data adapter
`warp_io.py` — E:\lpf_data\history parquet cache + Massive `/v3/snapshot/options` (Bearer auth,
cursor pagination, nested details/day schema, vwap-as-mid, no bid/ask). `MASSIVE_API_KEY` from env
or `~/.hermes/.env`. `shims/` replaces the original apps' yfinance helpers and run_utils.

## Notes
- SABR fit unit-scaled (F=1, K=K/S): alpha ~ F^(1−β); vendored bounds 0.01–3.0 assume ~$100 stocks.
- Chain prices are prior-session vwap/close — run after pipeline ingest for freshest spot.
- Bakry–Émery fixed: order-dependent chain weight→ricci→null→trapped→stability→singularity.
- `active_inference.py` has a script tail — import from `networks/active_inference_lib.py`.
- FTTF market finding: no linear spectral repair operator beats naive on real returns (2026-11-26 probe).

Status: ADAPTED & LIVE on all four islands + bearer/chaos/FTTF probes (2026-11-26).
