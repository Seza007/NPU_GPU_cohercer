# X18 cross-check: T1d harness

Reviewer (Luna, notesiitm) returned PASS-WITH-FIXES in chat but did not write this file. Recorded by the orchestrator, 2026-11-29.

## Reviewer findings

- Confirmed: all four W0 collector commands request `--repeats 3`; V1-placement checks GGUF-derived inventory and requires a completion marker; cooperative MemAvailable guard documented; 121 unit tests pass; `./run_matrix.sh --dry-run` selects 16 checks, executes none.
- MAJOR (claimed): W0 `no-xdna-library` arm still loads `{XDNA_BUILD_V3}/libggml-xdna.so` via `GGML_BACKEND_PATH`.

## Orchestrator check of the MAJOR — REJECTED

`bench/inkling/harness/matrix.json:105-141`: the `no-xdna-library` command has no `env` block and lists `GGML_BACKEND_PATH`, `GGML_XDNA_MODE`, `GGML_XDNA_PROFILE` under `unset_env`. `matrix_runner.py:93-99` maps `unset_env` keys to `None`, and `matrix_runner.py:197-198` pops them from the child environment. `mem_collect.py` does not reference `GGML_BACKEND_PATH`. The `GGML_BACKEND_PATH` entries at lines 100 and 178 belong to the neighbouring `xdna-off` and `override-tensor-ot` arms. The arm runs without the XDNA library.

## Verdict

PASS (T1d accepted; no open findings).
