# Gemini red-team pass — dampener ablation pre-reg (sha b48a2a080505cec0)

Run 2026-12-07 via Gemini web lane (same Edge browser, prompt pointed at
`docs/pre_reg_dampener_ablation_2026-12-07.md` in vikingdude81/lpf_warp,
asking for holes only, not fixes). Full response text recovered verbatim from
the page DOM (paragraph breaks normalized):

---

1. Fatal Control & Hypothesis Flaws

Missing Arm3 vs. Arm1 kill gate (the biggest loophole). Neither H1 (Arm3 vs. Arm0) nor H2 (Arm3 vs. Arm2) tests whether DSI adds anything on top of LPPL. Because Arm3 is LPPL AND DSI while Arm2 is dumb curvature only, comparing Arm3 to Arm2 confounds two changes at once. If crash_prob >= 0.5 carries 100% of the edge and dsi_z < 0 is pure noise (or slightly harmful), Arm3 still beats Arm0 and Arm2, both H1 and H2 pass, and you keep a useless DSI veto.

No conditional-specificity control. To prove DSI is doing real work rather than acting as a generic sub-filter on LPPL, you need Arm2b = LPPL AND dumb curvature (frequency-matched to Arm3) and/or Arm2c = LPPL AND time-shuffled/block-permuted DSI. Without holding LPPL constant, H2 does not test DSI specificity.

No volatility-targeting control. Halving exposure during high-volatility regimes mechanically raises Sharpe via volatility clustering even with zero directional or crash-prediction skill. If crash_prob >= 0.5 simply proxies elevated realized vol or IV, Arm3 can beat Arm0 and Arm2 purely through vol-scaling. A simple 20-day realized-vol or VIX threshold dampener (frequency-matched to Arm3) is missing.

Arm2 is crippled, asymmetric, and leaks.

- In-sample evaluation leakage: Arm2 calibrates its threshold on 2020–2021 ("first 2 years"), yet 2020–2021 sits inside the 2020-01-02 to 2026-11-25 test window.
- Ambiguous calibration target: Matching Arm3 activation frequency "within ±20%" does not state whether it matches Arm3 on 2020–2021 only or on the full 2020–2026 sample (direct lookahead), whether ±20% is relative or percentage points, or how a single threshold is chosen inside the band.
- Regime-freeze strawman: Calibrating a static scalar on 2020–2021 (COVID crash + 2021 melt-up) and freezing it for 2022–2026 can easily make Arm2 fire near 0% or near 50% of the time out-of-sample.
- Warmup & sign defects: A rolling 120-session quadratic fit starting 2020-01-02 has no specified 2019 warmup buffer—leaving Arm2 blind through the March 2020 crash. You also never define how the 2nd-order coefficient is z-scored (expanding, rolling, or full-sample leakage), and thresholding below a curvature value tests concave-down deceleration rather than super-exponential LPPL acceleration.

2. Lookahead, Leakage & Contamination

Contaminated episodes inside the binding window. Keeping Oct–Nov 2026 (the exact 4/4 discovery episodes) inside the primary test window and relegating their removal to a "sensitivity cut" lets in-sample data push a borderline CI above zero.

Mislabeling a historical backtest as "walk-forward." Freezing 4d76a9c does not eliminate cognitive/design lookahead: the thresholds (0.5, dsi_z < 0, 0.5x), dsi_windows, and gauge logic were engineered after observing 2020–2026 market data and inspecting E:\lpf_data\history.

No causality verification on 4d76a9c. The pre-reg assumes 4d76a9c is strictly causal without requiring a prefix-invariance test (signal(data[:t]) == signal(data[:T])[t]). Any full-series normalization, centered rolling window, or non-causal filter buried in dsi_z or the LPPL/SIND code silently invalidates the entire ablation.

Future leakage and factual error in friction calibration.

- 2026-12-01 through 2026-12-04 is 4 business days, not 10.
- Pulling spreads from December 2026 to model 2020–2026 is future microstructure leakage.
- Static spreads from 4 quiet days extrapolated via an unvalidated (OI rank)^(-0.5) rule across 7 years and unrelated sectors severely misprice panic regimes, where option bid-ask spreads routinely widen 3x–10x—precisely when a crash dampener activates or rebalances. This is indefensible when you already have historical Massive v3 options snapshots.

3. Universe & Sampling Flaws

Fake diversification. The 24-ticker list is not "uncorrelated sectors":

- GLD and IAU are identical spot-gold ETFs (pure double-counting).
- SPY, QQQ, IWM, XLK, SMH, NVDA, AMD, and MU put a third of the universe into overlapping US equity beta / tech / semis.
- XOM/CVX duplicate XLE, JPM/GS duplicate XLF, and CAT/DE duplicate XLI. Your effective independent sample size is far below 24.

Hindsight bubble-selection bias. Single names like NVDA, AMD, MU, SMH, COIN, LLY, and MRNA are the most famous 2020–2026 parabolic-run/crash names, biasing the universe in favor of a bubble/crash dampener.

Broken history & unpinned substitution loophole. COIN IPO'd on April 14, 2021 (missing all of 2020 and Q1 2021), and MRNA had sparse options liquidity in early 2020. Neither "clean options sessions" nor the sector-replacement list is pre-committed, letting you drop unfavorable tickers and hand-pick replacements after inspecting the data.

4. Statistical & Bootstrap Validity Flaws

Bootstrap failure under sparse events. Seven years (~1,735 sessions) divided into block=63 sessions yields only ~27.5 non-overlapping blocks. If Arm3 fires only during a handful of crisis clusters, Arm3 - Arm2 and Arm3 - Arm0 are zero on most days, producing a lumpy, skewed bootstrap distribution (including zero-activation resamples) where a plain percentile CI has poor coverage. You don't even specify the CI estimator (percentile, BCa, or studentized Ledoit-Wolf 2008).

Single-regime dominance risk. With no minimum episode count, no leave-one-year-out check, and no leave-one-sector-out check, a single crisis (March 2020 or a 2022 semi drawdown) can carry the entire 7-year Sharpe difference and pass an unstudentized bootstrap.

Undefined Sharpe & return accounting. You do not specify:

- Whether Sharpe uses excess returns over the risk-free rate (T-bills moved from ~0% in 2020–2021 to ~5.3% in 2023–2024) or raw mean/std.
- Whether uninvested cash during dampened periods earns the risk-free rate or 0%.
- Whether PnL is normalized by compounded equity (creating early-path dominance that violates block-bootstrap stationarity) or fixed notional.

Multiple comparisons & no practical effect floor. Evaluating 4 arms, 3 performance metrics, 2 windows, and a 3-horizon event table with unadjusted 95% CIs inflates false positives, and excluding 0 allows a statistically tiny, economically meaningless gain (e.g., +0.01 Sharpe) to keep the rule.

5. Unpinned Backtester Degrees of Freedom & Self-Deception Escape Hatches

Because zero ablation code exists yet, every omitted simulator detail becomes a tuning knob during implementation:

Execution & strategy mechanics are unspecified. Strike delta, DTE, entry cadence, profit-taking/stop-loss/roll rules, assignment handling, and whether dampening halves new entries only or trims open positions (creating churn) are all absent.

Next-open execution vs. snapshot data mismatch. "Executed on the next session's open" conflicts with standard EOD options snapshots unless you explicitly have historical open-bell NBBO snapshots; falling back to EOD quotes silently breaks the 1-session lag assumption.

Contradictory commission rule. "Every leg fill pays calibrated half-spread + fixed $0.65 contract round-trip" blurs per-fill vs. per-round-trip commissions and leaves expiring-worthless legs unspecified.

Unconstrained complexity ladder. If H1 passes and H2 fails, "keep whichever of Arm0/Arm1/Arm2 wins" has no significance threshold—a noise lead lets you ship Arm1 or Arm2.

Post-hoc rescue paths. There is no explicit clause banning Sortino, Max DD, or the 5/20/60-day event table from overriding a failed primary gate. Likewise, keeping failed gauges as "advisory telemetry" lets discretionary sizing quietly preserve the killed rule.

Concrete Fixes Ranked by Impact

1. Add Arm3 vs. Arm1 as a mandatory kill gate and fix the control arms. Require Arm3 to beat Arm1 (LPPL-only), Arm2b (LPPL AND dumb curvature, matched to Arm3 frequency), and a vol-target control (20-day realized vol or VIX dampener, matched to Arm3 frequency) on the primary metric. If Arm3 fails any of these gates, kill DSI.
2. Freeze the complete backtest simulator spec before writing code and run a causality unit test. Commit an explicit execution spec (exact contract selection, DTE, entry/exit/roll rules, new-entry-only vs. live-trim dampening, exact snapshot timestamp used for "next open" fills, exact commission per fill vs. expiry, fixed-notional vs. compounded equity, risk-free rate handling, excess-return Sharpe formula) plus an automated prefix-invariance test verifying 4d76a9c has zero lookahead. Develop and debug the simulator strictly on synthetic or pre-2020 data so you never peek at 2020–2026 during debugging.
3. Make the uncontaminated window the binding primary test and separate calibration from evaluation. Move Arm2 (and vol-control) calibration to pre-2020 data (e.g., 2018–2019) with explicit warmup buffers, OR start the entire evaluation window on 2022-01-03 after 2020–2021 calibration. End the binding primary window on 2026-09-30 (excluding Oct–Nov 2026); treat the full window including Oct–Nov 2026 as the non-binding sensitivity cut, not the reverse.
4. Fix the statistical inference and add concentration/effect-size gates. Replace the naive moving-block percentile CI with a Ledoit-Wolf (2008) studentized circular block bootstrap (or Newey-West HAC SEs on Sharpe differences) with Romano-Wolf/Bonferroni adjustment across the primary gates. Add hard pre-committed floors: minimum practical Sharpe lift (e.g., CI_low > 0 AND point estimate >= +0.05 or +0.10), minimum distinct dampened episodes (e.g., at least 12 independent date clusters across at least 3 calendar years), and a leave-one-year-out / leave-one-sector-out sign-consistency check.
5. Use historical snapshot NBBO (or vol-regime-scaled friction) instead of 4 days in Dec 2026. Compute fills directly from historical Massive v3 bid/ask quotes (with an explicit fallback rule for missing quotes) or calibrate a volatility-conditional spread model strictly from pre-window data, fixing the 4-vs-10-day error and removing Dec 2026 leakage.
6. De-duplicate and objectively construct the universe before touching data. Drop IAU (duplicate of GLD), eliminate index/sector-ETF overlap with single stocks (pick either non-overlapping sector ETFs OR sector-balanced top-liquidity constituents selected by an objective pre-2020 rule like Jan-2020 option volume rank, not hindsight 2020–2026 winners), drop COIN, formally define "clean options session," and pre-register the ordered backup ticker list.
7. Close the decision-rule loopholes. Add a binding no-override clause stating that Sortino, Max DD, and the event table are strictly diagnostic and cannot rescue a failed kill gate; require the same statistical hurdle (CI_low > 0 vs. Arm0) before adopting Arm1 or Arm2 under the complexity ladder; and remove failed gauges completely from the live desk UI rather than keeping them as "advisory telemetry."

---

Parent-review disposition (Hermes, 2026-12-07): accepted into v2 pre-reg with two
modifications — (a) Arm2b requested by Gemini is already our Arm2 (LPPL AND
dumb-convexity, frequency-matched), so no new arm for it; (b) the cache actually
starts 2016-12-05 (2513 SPY sessions, not 1789 from 2010 — v1 had a second
factual error), which enables Gemini's 2018-calibration option; we adopt
calibration 2018-01→2021-12 + binding eval 2022-01→2026-09. Gemini's
"4-vs-10 business days in Dec 2026" catch is confirmed correct.
