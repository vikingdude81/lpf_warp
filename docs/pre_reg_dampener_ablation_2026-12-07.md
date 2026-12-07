# PRE-REG — DSI×LPPL Kelly DAMPEN: 4-arm walk-forward ablation

Status: **PRE-REGISTERED 2026-12-07T04:02Z — written before any ablation code exists.**
Rule under test frozen at commit `4d76a9c` (run_options_desk.py): Kelly capital halved (10k→5k placeholder) when bubble gauge `crash_prob >= 0.5` AND DSI window-stat z-score `dsi_z < 0` (verdict CURVATURE-ONLY). Evidence to date: 4/4 sign-consistent disagree episodes (Oct–Nov 2026, 6-ticker semi/index desk). Reviewer red-team (Gemini, 2026-12-06) flagged: n=4 ⇒ 6.25% by coin flip; hyper-correlated universe; VWAP-only friction. This pre-reg exists to kill or keep the veto honestly.

## Hypotheses
- **H1 (value):** Arm3 (live rule) beats Arm0 (naive) on net-of-cost Sharpe; moving-block bootstrap 95% CI of the difference excludes 0.
- **H2 (specificity, the kill gate):** Arm3 beats **Arm2 (dumb curvature control)** on the same metric with CI excluding 0. **If H2 fails, the DSI veto is retired from the desk** and the simpler ladder stands. H1 passing without H2 = we keep only whichever of Arm0/Arm1/Arm2 wins (complexity ladder).

## Arms (identical candidate selection; only the sizing veto differs)
- **Arm0 — naive:** no gauges; constant sizing.
- **Arm1 — LPPL-only:** dampen 0.5x when `crash_prob >= 0.5` (SIND/LPPL bubble gauge as coded at `4d76a9c`), DSI ignored.
- **Arm2 — dumb curvature control:** no bubble gauge, no DSI. Dampen 0.5x when z-scored log-price curvature (2nd-order coefficient of rolling 120-session quadratic fit on log close) is below a threshold **calibrated once on the first 2 years only**, to match Arm3's dampen activation frequency within ±20%. Single scalar; never re-fit.
- **Arm3 — live rule:** exactly `4d76a9c` — `crash_prob >= 0.5 AND dsi_z < 0` ⇒ 0.5x. Zero parameter changes.

All gauges run frozen as shipped; **no re-tuning anywhere in any test window**. Walk-forward: expanding window, decisions executed on the next session's open after signal (1-session decision lag).

## Universe (24, pre-committed, uncorrelated sectors, ≥5y options history)
SPY QQQ IWM XLF XLK XLE XLU XLI | NVDA AMD MU SMH | JPM GS COIN | XOM CVX | GLD IAU | TLT HYG | PG KO | LLY JNJ MRNA | CAT DE
(Any ticker with <1,250 clean options sessions in window is dropped and substituted from same sector; substitution list logged.)

## Window
2020-01-02 → 2026-11-25. **Contamination note:** the Oct–Nov 2026 episodes behind the original 4/4 claim lie inside this window; since nothing is tuned (except Arm2's single scalar on 2020–2021), the whole window is walk-forward, but results are additionally reported **excluding** 2026-10-01→2026-11-25 as a sensitivity cut.

## Friction
- 10 business days (2026-12-01→04) NBBO bid/ask snapshots pulled for the 6 core semi/index names ⇒ per-name median half-spread as fraction of mid, scaled by (OI rank)⁻⁰·⁵ proxy to the rest of the universe.
- Every leg fill pays calibrated half-spread + fixed $0.65 contract round-trip (IBKR-ish).
- No modeling of borrow or assignment beyond standard CC treatment.

## Metrics & evaluation
- Per-arm capital-weighted PnL stream (daily), net of friction: **Sharpe (primary), Sortino, max DD** (secondary).
- Primary contrasts: Arm3−Arm0 and **Arm3−Arm2**. Moving-block bootstrap, block=63 sessions, 5,000 resamples, paired by date.
- Event table (secondary, ceiling_stats style): every Arm3 damp episode → counterfactual PnL delta of damped vs undamped sizing, fwd 5/20/60 sessions.
- Reported as `docs/dampener_ablation_2026-12-07/{results.json,report.md}` + commit, regardless of outcome. **Negative result is the default expectation to report.**

## What failure looks like
- H2 fails (CI contains 0) ⇒ DSI veto retired from run_options_desk.py; commit the removal with a pointer to this file.
- H1 fails and H2 fails ⇒ both gauges out of sizing; they remain as advisory telemetry only.
- Arm2 beats Arm3 ⇒ price curvature alone carries the whole effect; DSI demoted.

## Frozen inputs
- `dsi_windows` and bubble gauge params at `4d76a9c`; 0.5x factor; crash_prob threshold 0.5; safety_fraction 0.5; max_position_pct 0.10.
- Data: Massive v3 options snapshots + local E:\lpf_data\history daily cache (lpf_fresh lanes: 5090 primary, X99/4070 for parallel seed/cohort arms).

Signed: pre-reg hash recorded in commit message; reviewer (Gemini) red-team folded in before implementation begins.
