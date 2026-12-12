# Review: `cohercer serve` inhibitor wrapper

**Commit:** `ac1633c`  
**Verdict:** merge  
**Findings:** none (P0–P3)

## Checks performed

- Ran the requested suite from `ggml-xdna`:
  `python3 -m unittest tests.py.test_cohercer_cli tests.py.test_inkling_tuning tests.py.test_slots`
  — 135 tests passed.
- Ran the harmless `systemd-inhibit` + `systemd-run --user --scope` + shell `exec` experiment with the complete `sleep:idle:handle-lid-switch` lock. `/proc/<inhibitor>/task/<inhibitor>/children` reported the final `sleep` PID, and `ps` showed it as the inhibitor's direct child. The full inhibitor appeared in `systemd-inhibit --list` as a block lock for the unprivileged user, without a polkit prompt. Terminating the wrapper cleaned up the child and released the lock.
- Reviewed foreground signal forwarding, daemon startup/readiness cleanup, `status` and `stop`: state tracks the resolved command PID, while the inhibitor remains the `Popen` process waited on by serve. Stop and startup-timeout cleanup signal the tracked command; the inhibitor exits after its child exits. If the guarded scope is stopped by its OOM policy, the wrapped command exits and the inhibitor releases its lock.
- Reviewed the warm-experts command insertion and cgroup lookup. The warm helper is started by the guarded shell inside the systemd-run scope, alongside the server, so searching the server's cgroup for `warm_ranges.py` remains valid. The fallback guarded shell has the same helper placement.

## Scope

The live process experiment checked wrapper and lock behavior with `sleep`; it did not launch an actual `llama-server` or exercise a real memguard kill. Those paths were checked from the implementation and the requested unit tests.
