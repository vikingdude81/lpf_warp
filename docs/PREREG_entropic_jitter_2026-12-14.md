# PREREG — Entropic Jitter Arm on GCPU serve (A2D-J1), 2026-12-14

**Frame.** Entropic Order (EaaS-Core, arXiv:2503.22789): high-entropy fluctuations
in one DOF can *stabilize* another. The GCPU serve (freeze-lane + jail workers,
Patch-03 tree 0c43a80) is a controlled system where we can perturb the arrival
timing DOF and read function + latency DOFs.

**System under test.** GCPU FE serve, port 9111, WSL2/5070Ti, adapter vllm32,
--gpu-mem 0.62, --max-model-len 32768, agents=4, jail fallback mode
(GCPU_JAIL_NO_USERNS=1, GCPU_BWRAP=~/.local/bwrap/usr/bin/bwrap). Model Qwen3-4B-FP8
snapshot 96b30dc13593a244a5e59e84687309f53c375cfa. swarm4 truths pinned:
94931877133 / 125250 / 143 / 9007199254740991.

**Arms (paired, same prompts, same request counts).**
- **A (burst / low timing entropy):** all 4 prompts dispatched simultaneously,
  12 rounds, 2 s inter-round gap.
- **B (jitter / high timing entropy):** same 4 prompts per round, per-prompt
  arrival offsets ~ Exp(mean 0.6 s), same 2 s round structure. Offsets drawn from
  `random.Random(4100 + round)` — fully reproducible.

**Metrics.**
1. **Function identity (primary, invariant check):** every completed answer must
   exactly match its pinned truth. Expect 100% in both arms. Any miss invalidates
   the run (harness fault, not physics).
2. **Completion tail (primary directional):** per-round wall time from first
   dispatch to last completion. Paired across 12 rounds, two-sided **sign test**
   (no scipy; exact binomial). Pre-registered direction: median tail(B) < median
   tail(A) — added arrival entropy smooths queueing, i.e. fluctuation in timing
   DOF stabilizes service-latency DOF.
3. **Secondary, descriptive only:** per-answer latency spread (trimmed mean,
   20% trim) and wall overhead of the Patch-03 watchdog vs the 3.01 s swarm4
   baseline. No directional claim.

**Null discipline (standing requirement).** A is itself the state-matched null:
identical load, identical prompt set, identical totals — only the arrival
entropy differs. n=12 rounds; effect≈0 ⇒ no claim (no n-extrapolation). Events
(tail > median+2 MAD) counted, not averaged from tails.

**Honesty note / competing explanation.** Classical queueing theory predicts part
of the burst-vs-jitter latency gap (Kingman). The entropic-order reading is only
interesting if the effect *scales with injected fluctuation amplitude* or beats
both extremes; we record Exp(0.3 s) and Exp(1.2 s) dose levels for this dose test
as exploratory (flagged, not confirmatory).

**Namespaces / artifacts.** Script: gcpu worktree `experiments/swarm4_jitter.py`.
Evidence: `docs/a2d3-patch03-evidence/jitter-wsl-{burst,jitter}.jsonl`. Seeds
4100–4111 consumed by this design only.

**Decision rule.** Primary directional claim iff ≥10/12 rounds show tail(B) <
tail(A) (p ≤ 0.039 two-sided exact binomial). Otherwise: report as measurement,
no entropic-order claim.

---

## RESULTS 2026-12-14 (appended post-execution; pre-reg text above untouched)

**AMEND-0 (before any analysis):** first execution voided — harness baselined
`wall` on the dispatch offset instead of round start (tail became epoch-valued,
sign test compared completion timestamps: spurious wins_jitter=0 p=0.00049), and
stdout was not persisted. Harness corrected to the registered metric wording and
re-executed with file output; seeds unchanged (4100–4111, design-registered).
Void-run artifacts discarded; no partial result was read before the correction.

**Gate (metric 1) — BREACHED, 1/192 misses:** dose12 (EXPLORATORY arm), round 3,
prompt A: lat 13.041 s, answer did not contain pinned truth (final text not
recorded — harness limitation). Confirmatory arms: burst 48/48, jitter06 48/48;
dose03 48/48; dose12 47/48. Strict literal reading ("any miss invalidates the
run") ⇒ run VOID. Adopted reading (stated deviation): gate enforced on
CONFIRMATORY arms; exploratory-arm miss reported. Reading choice cannot rescue
the claim either way (decision below is NOT SUPPORTED under both readings).

**Primary directional (metric 2):** med round-dur burst 2.009 s vs jitter06
2.900 s. wins_jitter = 0/12, exact two-sided p = 0.00049. Pre-registered
direction FAILS decisively; observed direction reversed, dose-monotone:
dose03 2.456 < jitter06 2.900 < dose12 4.813 (mean offsets 0.3/0.6/1.2 s).
**Decision: NOT SUPPORTED.**

**Metric-design flaw disclosed:** the registered tail metric (first-dispatch →
last-completion) mechanically includes arrival offsets, so staggered arms pay
their offsets by construction. The confirmatory test is structurally biased
against B; a fair re-test needs (last-dispatch → last-completion) or per-prompt
latency as primary — which changes the registered metric, so it requires its own
amendment/prereg, not a reanalysis of this run.

**Secondary descriptive (metric 3, no claim):** per-prompt latency trimmed mean
(20%): burst 1.472 / jitter06 1.205 / dose03 1.439 / dose12 1.172. Event counts
(lat > med+2·MAD per arm): 23 / 15 / 22 / 14. Latency quantized at 1.0 s poll
granularity: burst 25/48 answers at ~2.0 s (agent-slot queueing collisions) vs
jitter06 13/48. Jitter reduces per-prompt queueing events — direction agrees
with entropic-order framing BUT has an obvious classical scheduling mechanism
(staggered arrivals avoid simultaneous demand spikes), and 1 s poll resolution
is coarse. Descriptive only; any confirmatory version needs finer polling
(≤0.1 s), a dispatch-relative primary metric, and fresh seed namespaces.

**Artifacts:** gcpu worktree `experiments/swarm4_jitter.py` (AMEND-0 corrected),
`docs/a2d3-patch03-evidence/jitter-wsl.jsonl` (242 lines).

## REVIEW ADDENDUM (round-6 methodology review, archived docs/reviews/gcpu-round6-jitter-2026-12-14.md)

Erratum (my earlier digests misdescribed the treatment): arrival offsets are **seeded
Python PRNG exponential** draws (`random.Random(4100+round).expovariate(1/mean)`) —
NOT QRNG-uniform. The executed experiment is a randomized-timing (PRNG) jitter test;
no physical-entropy claim is supportable from these artifacts at all. Additional
harness facts accepted into the record (all verified): `exact` is substring
containment of the expected number, not output equality; timing is wall-clock
`time.time()` with latency timing starting after the POST returns (POST time omitted
from dispatch-to-completion); arms always run in fixed order (burst first) —
arm-order confound unaddressed in this design.

Amended formal status per review: makespan outcome NOT SUPPORTED (kept);
service-latency/entropy mechanism UNTESTED by the registered metric; formal run
VOID under the literal gate rule (the confirmatory-only reading was a disclosed
deviation that does not retroactively satisfy the rule). AMEND-0 rerun on the same
design-registered seeds accepted as hygiene by the reviewer (voided run does not
spend the seed namespace).

v2 requirements if ever run (pre-register before any execution): fresh frozen seed
namespace; primary = round-level mean queue wait (server-side
execution_start − accepted/enqueued) or last-dispatch→last-completion fallback with
≤0.1 s polling + monotonic clock; counterbalanced arm order; correctness gate
enforced by harness (parsed output equality); any entropy claim needs a
QRNG-offsets vs arrival-matched PRNG control.
