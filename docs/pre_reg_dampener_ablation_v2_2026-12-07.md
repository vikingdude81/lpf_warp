# PRE-REG v2 — DSI×LPPL sizing DAMPEN: 6-arm ablation (supersedes v1)

Status: **PRE-REGISTERED 2026-12-07T04:40Z — written before any ablation code exists.**
Supersedes `pre_reg_dampener_ablation_2026-12-07.md` (v1 kept as record). Two review
passes folded in: Hermes parent review (5 flaws) + Gemini red-team
(`gemini_redteam_dampener_ablation_2026-12-07.md`). v1 factual errors acknowledged:
Dec 1–4 2026 is 4 business days not 10; SPY cache spans **2016-12-05→2026-12-03
(2,513 sessions)**, not "2010→2026, 1,789 rows".
Rule under test frozen at `4d76a9c`: Kelly capital halved when `crash_prob >= 0.5`
AND `dsi_z < 0` (verdict CURVATURE-ONLY). Evidence to date: 4/4 sign-consistent
episodes (Oct–Nov 2026) — explicitly quarantined from the binding window below.

## Arms (identical candidate selection & execution; only the sizing veto differs)
- **Arm0 — naive:** constant sizing, no gauges.
- **Arm1 — LPPL-only:** dampen 0.5x when `crash_prob >= 0.5`.
- **Arm2 — LPPL + dumb convexity (conditional-specificity control):** `crash_prob >= 0.5`
  AND curvature_z > +thr2. thr2 calibrated once in CAL window to match Arm3's
  activation frequency (closest match within ±20 percentage-points band; if none,
  gate G3 fails at run time — no post-hoc band widening).
- **Arm3 — live rule:** exactly `4d76a9c` (`crash_prob >= 0.5 AND dsi_z < 0` ⇒ 0.5x). Zero edits.
- **Arm4 — dumb convexity-only:** dampen when curvature_z > +thr4 alone (no LPPL).
- **Arm5 — vol-target control:** dampen when 20-day realized vol (log-close, annualized)
  > +thr5 alone. Calibrated in CAL window to Arm3 frequency (same rule as thr2).

**Curvature signal (Arm2/Arm4):** 2nd-order coefficient of rolling 120-session
quadratic fit on log close; z-scored against **expanding** moments using data ≤ t
(never full-sample); warm-up from 2016-12 means first valid signal 2017-07, well
before CAL window. Sign convention: positive curvature = convex (LPPL-style
acceleration) = dampen candidate. (v1's "< 0" was wrong-signed for the LPPL
analogue; corrected.)

## Windows (calibration ≠ evaluation)
- **CAL (calibration only, never scored):** 2018-01-02 → 2021-12-31. Used solely
  for thr2/thr4/thr5 frequency matching. Frozen after calibration.
- **PRIMARY binding eval:** 2022-01-03 → 2026-09-30. All gates below judged here only.
- **Non-binding sensitivity cuts (report, never decide):** (i) 2020-01-02→2026-09-30;
  (ii) 2022-01-03→2026-11-30 (re-includes Oct–Nov 2026 discovery episodes);
  (iii) 3x-friction stress (below); (iv) ETF-only universe subset.

## Universe (22, pre-committed; IAU and COIN dropped from v1)
SPY QQQ IWM XLF XLK XLU XLI | NVDA AMD MU SMH | JPM GS | XOM CVX | GLD | TLT HYG | PG KO | LLY JNJ MRNA | CAT DE
- IAU dropped (duplicate of GLD); COIN dropped (IPO 2021-04-14, history break).
- **No substitutions, ever.** Names with insufficient clean sessions simply
  contribute from their first clean options session ≥ 60 sessions before first entry date;
  "clean options session" = Massive v3 chain snapshot exists with ≥1 strike in
  [60,75] DTE and quoted bid>0.
- Hindsight-selection bias acknowledged (NVDA/SMH/MU/MRNA are famous 2020s runs);
  addressed only by sensitivity cut (iv), disclosed in report.

## Execution spec (frozen before code)
- Candidate = per name, at signal session t: strike with smallest |BS delta − 0.5|
  among chain strikes with 60 ≤ DTE ≤ 75 at t; delta from snapshot IV, r = rf.
  No eligible strike ⇒ no entry that day (same skip for all arms).
- Entry cadence: every 5th session from window start (identical date grid all arms).
  Sizing: 5% of fixed (non-compounded) $10,000 sleeve per name.
- Dampening halves **new entries only**; open positions never trimmed (no churn).
- Fills: **next-session (t+1) EOD mid**, option legs pay half-spread penalty
  (buy mid+hs). No next-open quotes exist historically; this lag is uniform.
- Hold to expiry; terminal value = last snapshot mark or intrinsic at expiry.
  No rolls, stops, or profit-taking. Assignment/early-exercise: American calls on
  non-dividend-paying ETFs treated as never early-exercised; dividends ignored
  (all universe ETFs pay qualified dividends; acknowledged approximation, uniform).
- Commissions: $0.65 per contract **per fill** (entry and any exit); expiry = free.
- Cash not deployed earns rf. Sharpe = annualized (√252) mean/std of daily sleeve
  P&L series net of rf (rf = 3M T-bill DGS3MO daily, frozen CSV committed with the
  simulator, pulled 2026-12-07).

## Friction (replaces v1's OI-rank scaling)
- Per-name half-spread: median of (ask−bid)/2 / mid over 0.4–0.6-delta strikes,
  measured from Massive v3 snapshots on **2026-11-16→2026-11-30** (10 business days,
  entirely outside binding window; measured directly for all 22 names — no cross-name scaling).
- Base run uses these; **stress cut triples all spreads uniformly** (crisis-widening proxy).
  Friction set is identical across arms within a run.

## Causality gate (must pass before any scored run)
Unit test: for 20 random t per name, signal(data[:t]) must equal the t-th value of
signal(full series) **exactly** (crash_prob, dsi_z, curvature_z, rv20). Any
full-series normalization/centered window in `4d76a9c` signals ⇒ abort, fix,
re-freeze commit, re-pre-register. Simulator developed/debugged exclusively on
synthetic data and pre-2018 slices; first binding-window run is a logged one-shot.

## Gates (all must pass for the DSI veto to survive; Romano–Wolf stepdown across G1–G5 at α=0.05)
- **G1 (value):** Arm3−Arm0 ΔSharpe: CI_low > 0 AND point estimate ≥ +0.05.
- **G2 (DSI adds past LPPL):** Arm3−Arm1: CI_low > 0.
- **G3 (specificity vs conditional dumb control):** Arm3−Arm2: CI_low > 0 AND ≥ +0.05.
- **G4 (specificity vs unconditional dumb control):** Arm3−Arm4: CI_low > 0.
- **G5 (not just vol-scaling):** Arm3−Arm5: CI_low > 0.
- CI: Ledoit–Wolf (2008) studentized **circular** block bootstrap, block=63,
  B=10,000, paired by date. (With ~1,190 binding sessions ≈ 19 whole-blocks;
  circular resampling keeps variance sane — acknowledged limitation in report.)
- **Concentration gate:** ≥12 distinct Arm3 damp episodes (clusters separated by
  ≥5 sessions) spanning ≥3 calendar years inside the binding window, else fail.
- **LOYO sign gate:** Arm3−Arm2 yearly ΔSharpe > 0 in ≥4 of the 5 binding years.
- **Adoption ladder:** adopting any of Arm1/Arm2/Arm4/Arm5 over Arm0 requires the
  same hurdle (CI_low > 0 vs Arm0, within RW family). No noise-led shipping.
- **No-override clause:** Sortino, Max DD, event table (fwd 5/20/60 counterfactual
  deltas) are strictly diagnostic; they cannot rescue a failed gate.
- **Telemetry clause:** if the veto fails, `crash_prob`/`dsi_z` sizing logic is
  *removed* from run_options_desk.py (no "advisory telemetry" remnant); display-only
  dashboard annotation is allowed but must not touch sizing.

## Reporting
`docs/dampener_ablation_results_2026-12-07/{results.json,report.md}` + commit
regardless of outcome. Negative result is the default expectation. Failure path:
H/G-gate failure ⇒ remove veto (commit pointer to this file); partial pass ⇒ report
which gate family broke; never iterate thresholds post-hoc (a second scored
binding-window run requires a v3 pre-reg with new freeze hash).

## Frozen inputs
`dsi_windows`, bubble gauge params, 0.5x factor, crash_prob 0.5, safety_fraction 0.5,
max_position_pct 0.10 at `4d76a9c`. Data: Massive v3 snapshots + E:\lpf_data\history
(local cache 2016-12→). Lanes: 5090 primary, X99/4070 for parallel cohort arms.

Signed: v2 freeze in commit message; supersedes v1 sha b48a2a080505cec0.
