# GCPU A2D-3 WSL Round 2 — External Review Verdict (2026-12-14)

Reviewer: ChatGPT (external review lane), thread "Review A2 bug and benchmarks"
(`https://chatgpt.com/c/6b1e6af9-0f58-83e8-be1a-5077b7274e1c`).
Subject: our commits `ba3a20d` (jail-matrix instrumentation + WSL results doc) and
`0c49abf` (memcpy converter + CUDA 13.1 amendment) on `port/blackwell-wsl`
(worktrees `/home/akbon/gcpu-wt-matrix`, `/home/akbon/gcpu-wt-memfix`; main untouched `36b063f`).
Input digest we sent: full 2x2 noq3/q3 x threads matrix + fresh-boot recheck
(overlap 7.16 ms / 6.99 ms reproduced; ASSERT 4/4; jail_exit1=0; feature-gap
finding for pre-rebuild agentd). Reviewer read the pinned commits + NVIDIA graph
API docs; did NOT independently execute the GPU parity suite.

## Adjudication table

| Question | Verdict |
|---|---|
| A. Fallback workspace race | **Open, credible defect; current test insufficient to dismiss** |
| B. Cross-arch replication | Deterministic host-side test first, then native Linux + WSL replication |
| C. Converter merge gate | **Hold** pending GPU byte parity, graph semantic preservation, negative tests |
| D. ThreadPoolExecutor sizing | Configuration + concurrency demonstrated; **saturation not qualified** |

## A. Race: overlap proves concurrency, not safety
- Overlapping intervals != overlapping access to the racing shared resource (`self.mnt` delete/recreate).
- Danger broader than FileExistsError: one call can delete/replace another's workspace with exit 0 both sides.
- Arithmetic-only tasks with empty workspaces are weak detectors; mocked reproduction remains evidence of reachable race.
- **Fix the shared workspace ownership rather than demanding a production failure first.**

## B. Deterministic host-only experiments (J01-J06) — the top priority
Barrier hook inside `Jail.run()` around the fallback workspace lifecycle (not jail_exec entry). Bounded test-only barriers with external timeout; never enabled in production.
- J01: one shared jail, two threads, barrier after `rm -rf` + before `makedirs` → must reproduce collision.
- J02: two distinct benign fixture files, overlapping exec → each invocation sees only its own fixture (distinct random marker, same filename).
- J03: overlap one invocation's execution with another's workspace prep → no lost/substituted files.
- J04: overlapping workspace synchronization → each returns its own correct file changes.
- J05: repeat J01-J04 after per-invocation workspace fix → all pass.
- J06: repeat under userns → normal-path regression control.
Preferred fix: per-invocation workspace dir inside the already-unique staging dir; pass invocation-specific workspace explicitly into `argv()`, outer namespace wrapper, and sync subprocess. Move staging + fd cleanup into `finally`. Check sync exit status (don't silently accept incomplete results). A whole-invocation lock is an acceptable stopgap but serializes the tool runtime.
Conclusion: shared-directory race is host-side, not Ampere-vs-Blackwell. Run host-only repro on X99 native + 5070 Ti WSL2 first; no agentd rebuild needed.

## C. Converter: approve the redesign, hold the merge
Approved changes: versioned entry point, negative failure codes, discarding partially rewritten graphs, static arena removal, bounds + unsupported-shape rejection, dependency/mutation return-code checks. CUDA 13.1 amendment reasonable with one qualification:

- **C1**: use explicit `cuGraphNodeGetDependencies_v2` / `GetDependentNodes_v2` / `AddDependencies_v2` (CUDA 12.8 exposes versioned dep APIs) — don't rely on header macro aliases; v2 with null edge-data returns `CUDA_ERROR_LOSSY_QUERY` when edge attributes would be lost → must fail-closed, not silently discard. Require clean compile under nvcc 12.8 AND 13.1 before merge.
- **C2 defects**: P1 only top-level nodes inspected (nested child graphs may hide memcpy nodes — recursively validate or explicitly reject; never return success-with-remaining-memcpys); P1 no final structural verification that targeted memcpys disappeared; P1 CUDA 12.8 compile portability unverified post-amendment; P2 build hardcodes sm_120 (ARCH=sm_86/89 no-ops); P2 rejected-capture handoff may need raw-graph cleanup outside converter-error branch; P2 `GCPU_MEMCPY_KERNEL_ONLY=0` is truthy under the Python env check.
- **C3 parity protocol**: same captured workload before/after (graph clone + node lookup APIs); standalone original capture as reference, then converted-inside-conditional-engine separately. Artifacts: manifest, nodes/edges before/after, replacement_map, memcpy_parameters, reference/converted output bins, guard_regions, verdict. Compare **canonical logical node identities** (raw handles unstable across clones). Invariants: node count unchanged, edge count unchanged, converted count == return value, kernel nodes += conversions, remaining targeted memcpys == 0, canonical edge set identical, non-targeted params unchanged, instantiate+replay ok, destination bytes exact, out-of-range bytes unchanged.
- **C4 negative matrix**: zero memcpy (return 0, unchanged); 1/255/256/257B; unaligned ptrs; MB-size; consecutive memcpys (chain preserved); fan-in/fan-out; 1500 conversions (no arena loss); nonzero offsets → -7; multi-row/depth → -7; H2D/D2H → -7; >64 in/out edges → -9; non-default edge attrs → reject (no silent flatten); **failure after earlier successful conversions → destroy partial graph, never instantiate** (most important).
- **C5 real-model parity**: ≥1 real graph per class (decode min+max batch bucket, prefill small+large, mixed, verification if enabled); restore identical inputs/KV/dest buffers before each replay; byte-compare copy destinations + logits/state (separate baseline replay nondeterminism); ≥3 independent input patterns x 10 replays per graph. No token-level-only acceptance.

## D. Pool: demonstrated vs not
Demonstrated: threads=1 serial; threads=8 overlap; overlap survives fresh boot. Untested: 8 simultaneous executions, workspace safety, throughput scaling. Use independent request generator (no 8 model agents needed); grid: simultaneous 4/8/16 x threads 1/2/4/8, equal-duration tasks; measure submit time, executor entry, workspace setup, exec, sync, publication separately; record peak concurrency, queue depth, wait percentiles. Note: current trace starts after executor begins — no queue-wait timestamp.

## Specific defects found in our commits
`ba3a20d`:
- **`gcpu_wsl_check.py:202` provenance check still hardcodes `r.get("mode") == "userns"`** → `== _exp_mode()`, or explicit `--expect-mode` arg (checker shouldn't depend on shell env matching server launch env).
- P0 (for concurrent fallback): shared workspace ownership unfixed.
- P1: trace start semantics differ between success and exception paths.
- P1: no executor queue-entry timestamp / queue depth in trace.
- P1: exception publication records omit some hash/length fields.
- P2: thread-count has lower bound, no upper bound.
- P2: final checker success message says userns regardless of cohort.
- Formatting-contract FAILs (correct answer + prose) should be classified separately from engine faults; do NOT relax published-hash or raw-markup gates.
- Accounting: clarify whether the 18 jail successes include startup canaries; keep workload calls and canaries separate in reporting.
`0c49abf`: C1-C2 above; no reason to restore static arena or positive error codes; compile+load ≠ correct graph execution.

## Fleet execution order (10 steps, 5090 excluded)
1. X99 host-only: deterministic jail race reproducer J01-J04 (original implementation; no model/GPU).
2. 5070 Ti WSL2 host-only: same reproducer → OS independence.
3. Both hosts: apply per-invocation workspace fix; repeat J01-J06 (fallback + userns paths).
4. X99 A2 sm_86: CUDA 12.8 converter validation (versioned APIs, native compile, synthetic byte parity, negative rejection).
5. 5070 Ti sm_120: CUDA 13.1 converter validation; same suite + real captured graph parity + conditional embedding.
6. X99 native Linux: q3 jail matrix t1/t8 (fixed fallback + userns cohorts, distinct workspace fixtures).
7. 5070 Ti WSL2: same matrix, identical test manifest.
8. RTX 3060 sm_86: Ampere regression (converter smoke, four-agent correctness, host pool stress).
9. RTX 4070 Ti sm_89: Ada regression (same).
10. 5070 Ti + X99: extended concurrency qual — 8-agent mixed traffic, randomized file fixtures, 100-task soak.
Caveat: 3060/4070 Ti are Windows-only today — qualify their intended Linux/WSL deployment env before calling results "native GCPU serve-stack regressions"; synthetic Windows CUDA experiments and WSL2 serve-stack qualification stay distinct cohorts.

## Merge gate checklist (0/12)
Patch 01: remove hardcoded userns provenance check; deterministic race reproduction; per-invocation workspace fix; concurrent distinct-fixture isolation pass; thread-pool saturation pass.
Patch 02: CUDA 12.8+13.1 clean builds; positive GPU byte parity; canonical edge preservation; unsupported+partial-mutation rejection; real-capture conditional-graph replay.
Integration: combined Stage-1d regression; 100-task Blackwell qualification.

Bottom line: "The most important next experiment is the deterministic workspace test — not another large GPU swarm. The most important converter experiment is byte-level replay parity — not another successful model boot. Keep main at its qualified state while closing these two independent merge gates. No additional expensive agentd rebuild until host-only race tests and standalone converter tests are complete."
