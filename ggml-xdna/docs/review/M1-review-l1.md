# WP-M1 Review (L1)

**Verdict: PASS**

## Checks

- `XdnaConfig::claim_mul_mat_id` defaults to `false`; environment parsing uses `parse_env_bool(..., false)`, and `GGML_XDNA_ALLOW_T2=1` forces it on.
- ACCEL `supports_op` rejects `GGML_OP_MUL_MAT_ID` when the claim is off. The IGPU implementation branch is unchanged. Initialization emits one INFO line with claim and T2 status.
- Tests cover ACCEL claim unset/on, T2 implied claim, dense Q4_K `MUL_MAT` invariance, and the R-10 memory ceiling. The hardening test also keeps the IGPU positive control.
- No broken `MUL_MAT_ID` test references identified in `tests/` or `tests/v2/`.
- CTest: `build` 16/16, `build-v3` 16/16, `build-v2-api2` 16/16, `build-v2-api3` 16/16 (64/64 total).
- `nm -D` check: the exported `ggml_backend_xdna_*` C symbol lists for `build` and `build-v3` are identical (9 symbols each). The complete dynamic symbol lists differ only in C++ symbols present in the API2 configuration but absent from API3; no new C ABI symbol is introduced by this change.
- All CTest invocations were serialized under `flock /tmp/ggml-xdna-build.lock`. No GGUF weights loaded; no sudo used.
