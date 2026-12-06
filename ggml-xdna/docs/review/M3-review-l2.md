# WP-M3 Review (L2)

**Verdict: PASS**

Reviewed against `docs/rust_qwen4_plan_r2.md` §5 WP-M3 (lines 324–338). The implementation provides the requested CLI, pure parsers, thin sampler, summary and pools ledger. No source, test, or fixture files were modified.

## Findings

- CLI is `--pid PID [--interval S] [--out JSON]`, with `--cgroup PATH` and `--count N`; the script is executable (`0755`). Imports are stdlib-only and module import has no I/O. `parse_args` and default `Path` constants do not read files; module functionality is reached only by calls or the `__main__` guard. `python3 -I` import passed.
- `parse_smaps` attributes each mapping's `Size` to exactly one pool and counts `Locked`, RSS and PSS independently. Fixture assertions verify group totals partition `size_bytes` and cover anonymous, heap, GGUF and other file mappings, accel and DRI paths, plus locked totals. GGUF path size/RSS are retained separately. Classification is ordered so heap/device paths are not mistaken for ordinary files. See `scripts/mem_census.py:145-210`; tests `tests/py/test_mem_census.py:121-177`.
- `/proc/PID/stat` uses the final `)` boundary, then extracts fields 10/12; nested parenthesis/space comm fixtures pass. IO, meminfo, sysfs GTT/VRAM, fdinfo DRM memory/resident/total, PSI some/full and cgroup current/swap/events parsers are covered by fixtures and tests. fdinfo values aggregate across provided fd texts, and unrelated DRM keys are ignored. See `scripts/mem_census.py:218-340` and tests `tests/py/test_mem_census.py:215-337`.
- The sampler reads stat first as its liveness check, tolerates other missing files, and returns `None` for a missing PID. CLI handles a gone PID with a valid empty report. Deltas/rates and min/max/last plus pools summary are covered by tests. See `scripts/mem_census.py:420-531, 557-744`; tests `tests/py/test_mem_census.py:338-714`.
- Fixture directory contains `smaps.txt`, `stat.txt`, `io.txt`, `meminfo.txt`, `fdinfo_0.txt`, `psi_memory.txt`, cgroup current/swap/events files, and sysfs GTT/VRAM files. RSS test uses `resource.getrusage` at `tests/py/test_mem_census.py:101-119`; it passed under the normal and constrained test runs. The live CLI smoke also ran under the 256000 KiB virtual-memory limit.

No blocking findings. The whole-run rate duration includes time from invocation through completion (including sampling overhead), while per-sample rates use sample elapsed time; this is a reasonable interpretation of the requested rates.

## Verification results

Commands were run from `ggml-xdna`.

1. `python3 -W error::ResourceWarning -m unittest discover -s tests/py -t . -p 'test_mem_census.py'`

   ```text
   Ran 53 tests in 0.022s
   OK
   ```

2. `(ulimit -v 256000 && python3 -W error::ResourceWarning -m unittest discover -s tests/py -t . -p 'test_mem_census.py')`

   ```text
   Ran 53 tests in 0.023s
   OK
   ```

3. `python3 -I -c "import sys; sys.path.insert(0, 'scripts'); import mem_census; print('OK')"`

   ```text
   OK
   ```

4. `(ulimit -v 256000 && python3 -I scripts/mem_census.py --pid $$ --count 2 --interval 0.05 --out /tmp/m3_review_smoke.json)` completed successfully. JSON inspection reported top-level keys `count, duration_s, finished_at_unix, interval_s, last, max, min, pid, pid_exited, pools, rates, reason, samples, started_at_unix`; `count=2`, `pid_exited=false`; sample keys included `cgroup, deltas, fdinfo_drm, meminfo, proc_io, proc_stat, psi_memory, smaps, sysfs, t`. `/tmp/m3_review_smoke.json` was deleted.

5. `python3 -W error::ResourceWarning -m unittest discover -s tests/py -t .`

   ```text
   Ran 468 tests in 11.379s
   OK (skipped=2)
   ```

Expected negative-argument tests print their validation errors to stderr while passing; they do not indicate suite failures.
