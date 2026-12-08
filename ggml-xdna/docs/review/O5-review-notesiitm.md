# WP-O5 review

## Verdict

PASS, with the documented worktree fixture error in full discovery. The focused
slot suite passes. No model was loaded.

## Tests

- Before fixes: `python3 -m unittest discover -s tests/py` — 501 tests,
  `FAILED (errors=2, skipped=2)`. The errors were the known missing
  `plan_ggml_xdna.md` setup error and the Qwen4 dry-run `KeyError` below; there
  was no separate assertion failure in this run. Standalone `test_slots` ran 24
  tests and errored on the same `KeyError`.
- After fixes: from `ggml-xdna/tests/py`, `python3 -m unittest test_slots` —
  `Ran 26 tests ... OK`.
- After fixes: from `ggml-xdna`, `python3 -m unittest discover -s tests/py` —
  503 tests, `FAILED (errors=1, skipped=2)`. All runnable tests pass; the sole
  error is the known missing `plan_ggml_xdna.md` in this worktree.
- Compared `build_serve_command` argv against commit `e6a9cfd` for all five
  presets with slot persistence off: byte-identical.

## Findings

- [cohercer.py:3496](/home/eternal_whisker/.t3/worktrees/NPU_GPU_cohercer/t3-6d168414-bb8c5c9cad820838/ggml-xdna/scripts/cohercer.py:3496) — **Medium, fixed.** The fallback expression in `row.get("anon_need_bytes", row["ram_need_bytes"])` was evaluated eagerly, so reports containing `anon_need_bytes` but no legacy `ram_need_bytes` raised `KeyError`. Use an explicit membership check; the Qwen4 dry-run now passes.
- [cohercer.py:583](/home/eternal_whisker/.t3/worktrees/NPU_GPU_cohercer/t3-6d168414-bb8c5c9cad820838/ggml-xdna/scripts/cohercer.py:583) — **Medium, fixed.** `Path.is_file()` followed matching symlinks during quota accounting, allowing symlinks to be considered prune candidates. Pruning now uses `lstat()` and `stat.S_ISREG`, and rejects a symlink as the slot directory itself. Tests confirm regular files are pruned while matching file and directory symlinks and their targets remain untouched.
- [cohercer.py:635](/home/eternal_whisker/.t3/worktrees/NPU_GPU_cohercer/t3-6d168414-bb8c5c9cad820838/ggml-xdna/scripts/cohercer.py:635) — **Low, fixed.** `$` in the slot-name regex could accept a trailing newline. `fullmatch()` now enforces the full allowed character set; a newline case is covered.
- [cohercer.py:554](/home/eternal_whisker/.t3/worktrees/NPU_GPU_cohercer/t3-6d168414-bb8c5c9cad820838/ggml-xdna/scripts/cohercer.py:554) — **Reviewed, no finding.** The path is expanded and resolved before the ADATA check. Tests cover absolute paths, a symlink into `/run/media`, relative paths, and `~` expansion; each is refused before filesystem probing.
- [cohercer.py:642](/home/eternal_whisker/.t3/worktrees/NPU_GPU_cohercer/t3-6d168414-bb8c5c9cad820838/ggml-xdna/scripts/cohercer.py:642) — **Reviewed, no finding.** The request matches upstream: POST `/slots/0?action=save|restore` with JSON `{"filename":"cohercer-<name>.bin"}`. The read-only check of `~/llama.cpp-qwen4/tools/server` confirms this route/body and upstream filename validation.
