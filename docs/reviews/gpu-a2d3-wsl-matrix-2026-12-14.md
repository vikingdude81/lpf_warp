# GCPU A2D-3 WS2 jail-matrix + Blackwell memcpy — review digest (2026-12-14)

Companion to gpu-a2d3-memcpy-review-kit-2026-12-13.md (patches 01/02 authored from your prior review).
Private repo gcpu-x99, branch `port/blackwell-wsl` now at commits:
- `ccd4615` Blackwell port + QWEN3 optional flag
- `ba3a20d` jail-matrix instrumentation + results doc (patch 01 applied + checker cohort amendments + docs/RESULTS_WS2_MATRIX_2026-12-14.md)
- `0c49abf` memcpy converter patch 02 + CUDA 13.1 toolchain amendment (NOTES_cuda13_amendment.md)
`main` untouched at `36b063f`. Both patches applied in **separate worktrees** per your protocol.

## Environment
Hub Windows + WSL2 Ubuntu-24.04, RTX 5070 Ti (sm_120), driver 621.01, nvcc CUDA 13.1, vLLM 0.14.1. Qwen3-4B-FP8 engine, adapter vllm32, 4 agents, GCPU_MEMCPY_KERNEL_ONLY=1, GCPU_JAIL_NO_USERNS=1 (forced fallback cohort), GCPU_JAIL_TRACE=1. 5090 excluded by protocol.

## Matrix results (ports 8901-8904 + recheck 8905)

| Cell | swarm ASSERT | jail exit-1 | traced overlap | infra_error |
|---|---|---|---|---|
| noq3 × t=1 | 0/4 | 0 | n/a | 0 |
| q3 × t=1 | 4/4 | 0 | none (serial) | 0 |
| noq3 × t=8 | 0/4 | 0 | n/a | 0 |
| q3 × t=8 | 4/4 | 0 | 1 pair, 7.16 ms | 0 |
| q3 × t=8 recheck (fresh boot) | 4/4 | 0 | 1 pair, 6.99 ms | 0 |

Findings:
1. The pre-rebuild `libsbx_agentd.so` (no `-DGCPU_QWEN3`) cannot parse Qwen3 tool calls at all: 0 executions, raw `<tool_call><|im_end|>` leaking into finals, thread-count independent. The old-vs-rebuilt axis is a feature gap, not a concurrency variable.
2. Real concurrency achieved and reproduced: run_start_ns/run_end_ns overlap ~7 ms at threads=8; zero overlap at threads=1.
3. **The fallback workspace race you identified (jail.py mnt delete/recreate; FileExistsError in your mocked test) did NOT manifest** under proven overlap: 18 jail successes across 5 boots, zero collisions, zero exit-1, zero infra_error, no jail restarts.
4. Checker amendments: two "userns cohort" expectations were hardcoded; made cohort-aware via GCPU_JAIL_NO_USERNS.
5. One checker FAIL class remains: "final containing only one number" — model phrasing, not engine fault (calls=1, placement JAIL, no raw markup).

## CUDA 13.1 amendment to patch 02 (your source did not compile here)
cuda.h:166-168 binds unversioned cuGraph* to _v2 (extra CUgraphEdgeData arg); driver 621 exports NO v1 graph symbols (dlsym-verified). Amendment: nullptr edgeData at the 5 call sites — v1 semantics preserved. Compiles sm_120 RC=0; loads under real driver; exports only convert_memcpy_nodes_v2 (v1 entry absent; loader version gate is real). Side discovery: the shipped cu12 memcpy_fix.so resolves graph symbols via dlopen (only libc NEEDED); the .bak build with direct v1 imports could never bind under driver 621.

## Open gates we want your challenge on
A. Race non-reproduction: is ~7 ms overlap × 4 tasks too weak a probe? We consider longer/diskier jail tasks and forced mnt-recreate timing as escalation options — or should we consider the mocked test sufficient proof-of-risk and treat production absence as timing luck?
B. Cross-architecture replication plan: identical matrix on X99 A2 (sm_86, nvcc 12.8, native Linux, bwrap available) — same fixtures, threads ∈ {1,8}. What would falsify "Blackwell-timing artifact" vs "pre-existing engine race" fastest? Should we add a determinism hook (e.g. barrier injection inside jail_exec) to force the mnt window?
C. Patch 02 merge gate: GPU byte-for-byte parity on real captures + negative reject. Minimal robust capture protocol for parity (node counts, edge lists, memcpy node ids before/after)?
D. threads=1 seriality: is zero-overlap-at-t1 + ~7ms-at-t8 evidence the ThreadPoolExecutor sizing works, or do we need saturation evidence (queue depth) under 8 concurrent agents?

Reply with: verdicts on A-D, any defects you spot in the two commits, and the exact next experiment ordering across the fleet (X99 / 4070 Ti / 3060 / 5070 Ti; 5090 excluded).
