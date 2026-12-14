# GCPU A2D-3 WSL Round 3 — External Review Verdict (2026-12-14)

Reviewer: ChatGPT (external review lane, GPT-6 Luna, high reasoning), conversation "Review Repository Improvements" on the user's account; reviewer read the live repo via its GitHub lane (commit links cited in-reply).
Subject under review: Patch-01 fix package on `vikingdude81/gcpu-x99` branch `port/blackwell-wsl`:
- `4a2fe3e6` test-only J01–J04 host-only barrier reproducers (`experiments/jail_race.py`)
- `6ee77af` fix: per-invocation stage/ws dirs keyed by task id (production `jail.py` `_run_shim`/`_exec_jail`)
- `0b9170e` cohort-aware checker gate in `gcpu_wsl_check.py`
- `7f64b06` verification record `docs/A2D3_WSL_SERVE_VERIFY_2026-12-14.md` (5070 Ti WSL jail_fallback fleet: health green, checker PASS, swarm4 4/4, jail.jsonl hash audit)

## Verdict: CHANGES_REQUESTED for a production merge — race item CLOSED

> The workspace ownership race itself is fixed, and the reported J01–J04 runs plus the four-agent WSL swarm are good evidence to close R2's race finding. I don't see a remaining shared-workspace path in Patch-01: fallback calls now use unique stage/ws directories, and execution and sync both target that call's workspace.

### Must-fix 1 — cleanup must cover failure paths
Caller removes stage only on the normal return path. Exceptions during setup, Popen, sync, or result handling can leave the per-call workspace behind; if Popen fails, the opened BPF fd is not closed. Remedy: cleanup and fd closure in `finally` blocks + a failure-injection check confirming temp files and descriptors are reclaimed.

### Must-fix 2 — fallback storage needs an aggregate bound
In fallback mode `ws` is a regular host directory. The configured disk limit applies to the userns tmpfs path, not this workspace; RLIMIT_FSIZE limits each file, not total usage. Concurrent calls can consume unbounded host storage. Remedy: per-call cap + aggregate limit across active calls, or a bounded scratch filesystem with concurrency admission.

### Secondary notes
- Publication path does NOT use hardlinks (jail.py returns changed-file bytes; agentd_host.py serializes into the response ring) — independent of the new workspace names; output-hash parity stands.
- Evidence for closing the race item is sufficient (J01 = old window + its removal; J02–J04 = overlapping-call isolation). Reviewer recommends archiving the raw X99 and WSL J01–J04 outputs with the exact tree SHA for an independently auditable fleet record.
- Checker cohort gate is sound for mode-mismatch detection, but `--port` PASS attests readiness/provenance, not that the live process loaded this exact tree.

### Converter `0c49abf`
HOLD remains correct: source still calls unversioned `cuGraph*` names (strict explicit-`*_v2` gate unmet in source), and the converter does not recurse into conditional child graphs — nested-memcpy P1 unresolved; GPU parity gate self-declared open, so C3–C5 unmet. Keep converter out of any Patch-01 merge.

## Follow-up lane (Patch-02, not yet started)
1. `finally`-block stage/ws cleanup + BPF fd close on all failure paths + failure-injection test.
2. Fallback-mode storage quotas: per-call + aggregate bounds.
3. Archive raw J01–J04 battery outputs (both hosts) with tree SHA in the repo.
4. Optional: code-revision attestation in serve health (build id) so checker PASS pins the tree.

## Discord digest
Posted to GCPU thread 1581406394412834958, message id 1582084352362414154 (2026-12-14).
