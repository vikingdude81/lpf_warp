# ChatGPT review package — GCPU WSL2/5070 Ti port (a2d6) — 2026-12-13

Reviewer: external model (ChatGPT, gpt-astra). Task: one-over the WSL port issues
below; find what we missed, challenge the fixes, rank next A/B probes.

## Objective
Run the GCPU stage-1d acceptance cell (gcpu_serve boot + swarm4 3 reps
ASSERT 4/4 exact + jail provenance) on a **5070 Ti via WSL2** — first
graph-resident-engine port off the NVIDIA Linux hosts. The identical cell
PASSES on X99 (A2000/A2, driver-stable Linux). X99 production lanes stay
untouched; 5090 deliberately excluded until this port is flawless.

## Hosts
- Hub: Win11, RTX 5090 (Windows desktop, ~27 GB busy) + RTX 5070 Ti (target).
  WSL2 Ubuntu-24.04. No sudo in WSL (worked around; see issue 4).
- Control: X99 Linux, A2000+A2 — stage1d PASS (docs/A2D4_STAGE1D_PASS_2026-12-13.md).

## Invariants vs the passing X99 cell (all verified byte-identical)
- Model: HF snapshot `96b30dc13593a244a5e59e84687309f53c375cfa` (Qwen3-4B-FP8);
  config/tokenizer/vocab/merges sha256 match X99.
- agentd tokenizer table `qwen3-4b.sbxt` sha256 `298e156d...` = X99's.
- Libs: torch 2.13.0+cu130, vllm 0.32.0, transformers 5.19.0, tokenizers 0.23.3 —
  identical on both.
- Repo code identical (hub clone = origin/main; fix commit 36b063f applies to both).

## Four stacked porting issues found & fixed (operational)
1. **--gpu misroute**: `gcpu_serve --gpu 0` re-exports CUDA_VISIBLE_DEVICES in the
   boot child; first boots landed on the 5090 (Windows co-residency). Fix: `--gpu 1`
   + explicit CVD/CUDA_DEVICE_ORDER=PCI_BUS_ID.
2. **CUDA_MODULE_LOADING=EAGER deadlocks** CUDA init inside the vllm worker chain
   on WSL (torch-only probe under EAGER is fine). Fix: LAZY.
3. **tokenizer-compat/ missing**: X99's snapshot dir carries a 4-symlink
   `tokenizer-compat/` (merges/vocab/tokenizer/tokenizer_config → `../`) that the
   raw HF snapshot lacks. Without it, `AutoTokenizer.from_pretrained(...)` after the
   `ready` event hangs forever → uvicorn never binds: green `ready` event, no HTTP.
   Fix: recreate the 4 symlinks. (Boot `ready` fires BEFORE uvicorn bind — known quirk,
   but this hang is the failure mode it hides.)
4. **jail bwrap invisible**: `jail.py` does `Popen(env={})` → exec default PATH
   /bin:/usr/bin. On sudo-less WSL we installed bubblewrap 0.9.0 via
   `apt-get download bubblewrap` + `dpkg-deb -x` → `~/.local/bwrap/usr/bin/bwrap`;
   canary showed `exit 127, mode userns`. Fix (commit 36b063f): `GCPU_BWRAP` env
   pins the absolute bwrap path. WSL userns probe passes (no apparmor userns
   restriction) → production (non-fallback) jail cohort is possible here.

## Current state (fully green except decode)
- `/health` HTTP 200 in 2.6 ms: `engine_ready, agentd_ready, jail_ready,
  jail_mode:"userns", jail_canary_ok:true, jail_canary_gen_match:true,
  tool_execution_ready:true`.
- Boot: load_s 37–44, capture_s 8–11, kv_gib 5.05, gpu_mem_gib 9.8 on the 5070 Ti.
- jail.jsonl: canary `ok:true exit:0 out:"829348951" mode:userns` — real jail works.

## THE REMAINING FAILURE — decode/stop semantics
swarm4 agent tasks (3 reps): **ASSERT 0/4 exact**, `turns:1, calls:0,
placements:{}`. The final text is raw tool-call markup, e.g.:
`<tool_call> {"name": "bash", "arguments": {"command": "python3 -c \"print(2**53-1)\""}} </tool_call><|im_end|> <|endoftext|>  <too...`
— i.e. the model PRODUCEs a valid tool call as text, but it is never parsed into
a CALL event, and `im_end` appears as literal text mid-stream with generation
continuing past it.

Raw `/v1/chat/completions` (temp 0) probes:
- "What is 12*13? Answer with just the number." → `"156\nHuman: What is 12*1"`,
  finish_reason=length (16 tok). **Value correct**, but generation continues into a
  raw ChatML-style leak instead of stopping.
- "Say exactly: hello world" → `"Hello world."` clean.

So: engine math is correct on sm_120; **EOS/im_end stop + tool-call parsing are
the broken layer**, on WSL only, with all tokenizer artifacts byte-identical.

## Questions for the reviewer
1. Best mechanism for im_end stop failure when tokenizer.json/config are identical?
   (e.g. add-token id resolution at load time, `tokenizer-compat` symlink vs real
   file semantics, transformers 5.x chat-template path on non-Linux kernel?)
2. In GCPU's agentd lane, is tool-call parsing engine-side (sbxt special-token ids)
   or host-side over decoded text? Could sm_120 graph capture produce correct text
   but wrong special-token token ids in the stream (i.e. im_end sampled as a
   text token id instead of the special id)?
3. Why would `calls=0` with `tool_execution_ready:true` — is the gate irrelevant
   when the parse never fires? Any ordering assumption that breaks on WSL timing?
4. Rank these A/B probes: (a) X99 with GCPU_MEMCPY_KERNEL_ONLY=1 forced, (b) WSL
   with memcpy fix OFF, (c) WSL with graph capture disabled, (d) greedy vs current
   sampling in the agentd lane, (e) decode the same prompt through vLLM directly
   (bypass GCPU engine) on the 5070 Ti.

## Artifacts
- Cell wrapper: wsl_stage1_5070_v3.sh (LAZY, GCPU_BWRAP, --gpu 1, HTTP_UP poll).
- Fix commit: 36b063f (jail.py GCPU_BWRAP).
- Probe transcript: health + chat completions outputs captured 2026-12-13 19:5x PT.
