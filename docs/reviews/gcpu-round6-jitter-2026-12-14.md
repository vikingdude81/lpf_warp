# Round-6 review — A2-D-J1 entropic jitter methodology (ChatGPT lane, 2026-12-14)

Conversation 6b1e5bab-7250-83e8-96f0-ea2fb19eec4e, "Review Repository Improvements".
Request: methodology audit of A2-D-J1 (verdict NOT SUPPORTED), adjudication discipline, v2 design.

## Verdict (reviewer, verbatim highlights)

Adjudication — do NOT treat as evidence that entropic jitter stabilizes service latency. Scoped verdict:
- Observed makespan result: **NOT SUPPORTED**; the measured tail went the other way.
- Service-latency or entropy mechanism: **UNTESTED** by this primary metric.
- Formal preregistered run: **VOID** under the preregistration's literal rule that any non-exact answer invalidates the run. The confirmatory-only interpretation is a disclosed deviation, but it does not retroactively satisfy that rule.

Metric-bias precision: including arrival delays is *appropriate* if the outcome is total elapsed time for the whole batch; it is *confounded* if the intended outcome is whether jitter improves service after a task arrives. So 0/12 is meaningful for the makespan outcome, cannot adjudicate the other. Exploratory per-prompt summaries = leads, not a replacement primary.

**Harness/protocol mismatches the reviewer found in the committed artifacts (ALL THREE verified true against `experiments/swarm4_jitter.py` @ 5f6687a):**
1. Offsets are **seeded Python PRNG exponential** (`random.Random(4100+rnd).expovariate(1/mean)`), not QRNG-uniform as my digests said. "The current artifacts support a seeded PRNG exponential-jitter experiment, not a QRNG-uniform one."
2. `exact` = **substring containment** (`EXP[k] in final`), not exact output equality.
3. Timing uses `time.time()` (not monotonic) and latency timing **starts after the POST returns** → recorded dispatch-to-completion omits POST time.

AMEND-0 & seeds: re-execution on the same design-registered seeds **acceptable** (run voided before inspecting partials; a voided run does not spend the confirmatory seed namespace; preserving registered draws avoids changing the treatment schedule while fixing the harness). For v2 use a **fresh seed namespace frozen in the new prereg** — estimand, timing method, and polling resolution all change, so the new run must stand on its own. Preserve the voided run + AMEND-0 record, don't replace.

v2 design:
- last-dispatch→last-completion is better than the batch tail but discards earlier-task information. Preferred **primary: round-level mean queue wait** = mean(execution_start − accepted/enqueued) over the four tasks, using **server-side timestamps**; key secondary: round-level mean accepted-to-completion latency; per-task distributions descriptive.
- Analyze the 12 paired rounds as independent units; register direction, paired test, tie handling, effect-size interval in advance.
- **Randomize/counterbalance arm order within rounds** — current harness always runs burst first, dose arms afterward.
- If no server timestamps: poll ≤0.1 s, monotonic clock, record the completion *interval* (not first-observed completion as exact).
- Define the correctness gate before the run and have the harness enforce it: parse actual tool output vs expected; do not emit a confirmatory verdict when the gate fails.
- Entropy claim needs a **QRNG-offsets vs control schedule matched for arrival-time distribution and dose** comparison; state whether the hypothesis concerns physical entropy or merely randomized timing. Burst-vs-jitter alone cannot identify an entropy-specific effect (classical scheduling predicts smoothing benefits).

## Own action items from this review
- Erratum on pre-reg RESULTS + Discord digest: "QRNG-uniform" → PRNG exponential (seeded, expovariate).
- Formal status of J1 amended per reviewer: makespan NOT SUPPORTED / mechanism UNTESTED / formally VOID under literal gate rule (disclosed deviation stands, but does not cure the rule).
- v2 prereg (if run): fresh seeds, dispatch-relative + server-timestamp primary, counterbalanced arm order, matched-randomness control for any entropy claim.
