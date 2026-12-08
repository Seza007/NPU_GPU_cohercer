# WP-O1 adversarial review

**Verdict: FAIL**

**Test result:** `python3 -m unittest discover -s tests/py -q` ran 496 tests, skipped 2, and failed suite setup with the known missing `plan_ggml_xdna.md` (`FileNotFoundError`); no WP-O1 test failure was reported.

- `ggml-xdna/scripts/cohercer.py:3242` — **High** — `serve --extra-arg=--moe-cache-mib=1920` (or split-argument form) overrides the generated argv value, but preflight only models the top-level `--moe-cache-mib`/preset value; explicit `--n-cpu-moe` still takes this path and does not close the gap. Resolve and validate the effective passthrough cache value before preflight, and use it for flag support checks and GTT accounting (including `--moe-cache-mib 0` as an override).
- `ggml-xdna/scripts/cohercer.py:3242` — **High** — inherited `LLAMA_ARG_MOE_CACHE_MIB` is honored by upstream `common/arg.cpp` but is not read into the preflight estimate; the launch can allocate a cache that GTT need omits. Include the effective environment value in resolution/accounting or explicitly override/remove it in the child environment; apply the same treatment to the CPU-share environment override.
- `ggml-xdna/scripts/cohercer.py:3327` — **Critical** — `--force` allows a MoE serve whose predicted GTT exceeds 10.88 GiB to launch, contrary to the Rust plan's hard stop line and “never --force past guards” rule. Keep `--force` for permitted overrides, but always refuse a GTT-stop-line violation.
