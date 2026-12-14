# ChatGPT (Dot) review — GCPU A2D-3 WSL serve, Round 4 (2026-12-14)

Conversation: chatgpt.com/c/6b1e5bab-7250-83e8-96f0-ea2fb19eec4e · model GPT-6 Luna (High) · generation 3m14s
Tree reviewed: port/blackwell-wsl @ 7134807 (fix d736097 + X99 parity addendum)

## Verdict: CHANGES_REQUESTED (narrow)

> The workspace race is closed: the per-call workspace and the archived WSL/X99 J01–J04 results are convincing. The WSL swarm also shows four concurrent tasks completing with exact answers. I would not require more race repro work before merging that fix.
>
> Patch-02 still has merge blockers:
>
> 1. **The finally block does not cover all setup failures.** Reservation happens before mkdtemp, input-tar construction, manifest writes, and os.open; the try starts only after those steps. A failure there can leak the reservation and partial stage, and an os.open failure can leave both. Move the protected region to cover every operation after reservation, with stage and fd initialized to None. H01/H02 test Popen and sync failures, but don't exercise these earlier failure points.
>
> 2. **The workspace cap is checked after the resource use.** The command runs, then host-side sync.py walks the workspace, reads files into memory, and creates out.tar; only afterward does _dir_bytes() reject an over-cap workspace. That protects the VFS from receiving the oversized result, but it does not prevent a command from filling host storage or exhausting sync memory first. Use a hard per-call limit during execution and an aggregate limit that accounts for staging copies and concurrent workers. Also account for file and directory counts, since summing file st_size alone doesn't bound inode or metadata use.
>
> 3. **H05's test can report PASS without proving refusal.** The harness computes okB but never uses it; check() only checks residue. The archived H05 output does show B refused, so this run's result is positive, but a future regression that allows B to run could still produce "PASS." Make the test fail unless A succeeds and B is refused with JailCapacityError.
>
> 4. **H07b does not verify an OOM kill.** The harness runs sleep 30 with a short wall timeout, which tests timeout cleanup. If the claimed case is the jailed child being OOM-killed, add a test that actually exercises that path. If the host worker itself can be OOM-killed, Python's finally cannot run; add stale-stage cleanup on worker startup or otherwise account for abandoned stages.
>
> The converter stays HOLD, unchanged from Round 3. I would approve Patch-01/02 after these fallback resource-bound and coverage gaps are closed; the race fix itself is ready.

## Patch-03 work plan (responds to items 1–4)
1. run(): take the reservation first, then open try immediately; stage=None/fd=None, guarded finally covers mkdtemp / tar build / manifest / os.open failures. Harness: inject raises at each setup step (mkdtemp, tarfile write, manifest write, os.open).
2. Hard limits DURING execution: RLIMIT_FSIZE per file + periodic _dir_bytes watchdog sampling the live ws during the child's run (kill child on breach), plus file/dir entry-count bound (inode guard). Aggregate accounting to include staging tar bytes.
3. jail_hygiene.py H05: hard-assert A ok AND B refused with JailCapacityError (residue check alone insufficient).
4. H07b: real OOM path — jailed child memory-limited (prlimit --as or cgroup) so kernel OOM-SIGKILL fires; plus worker-startup sweep of stale stage dirs (covers host-worker OOM where finally never runs).
