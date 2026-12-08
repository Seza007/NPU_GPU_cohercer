Verdict: PASS-WITH-FIXES
Tests: `Ran 496 tests in 13.528s` — `FAILED (errors=1, skipped=2)`; the sole error is the known `TestPlanConformance` setup failure because `plan_ggml_xdna.md` is absent from this worktree.

`ggml-xdna/scripts/cohercer.py:2393,3241,3573` — High — `--extra-arg=--moe-cache-mib=...` takes precedence in argv, but cache resolution/preflight only sees the dedicated option and preset; the actual cache can therefore exceed the GTT estimate and bypass `--help` support detection — parse cache flags from passthrough arguments into the effective settings before support checks and preflight.
