# WP-Q1 review (L2)

**Verdict: PASS**

Reviewed against `docs/rust_qwen4_plan_r2.md` §5 WP-Q1 (367–385).

## Findings

- `scripts/moe_place.py:237-273, 309-318, 410-411` implements `place_tensors` with all eight planned byte pools (`vulkan0`, `vulkan_host`, `xdna_host_pinned`, `cpu_repack_anon`, `cpu_anon`, `cpu_file`, `lazy_file`, `hot_cpu_file`) plus documented `skipped_mtp`.
- `scripts/moe_place.py:128-155` performs CPU feature detection only when called on x86 without injected text; both `cpuinfo_text` and `machine` are injectable. x86 base and AVX-512 sets are correct; `scripts/moe_place.py:47-50` defines the aarch64 NEON set. The isolated import check below passed.
- `scripts/moe_place.py:172-186, 221-233, 327-385` keeps input-layer tensors on CPU, excludes them from repacking, applies the lazy mmap/arch/mode/size rules, gates XDNA expert placement on `claim_mul_mat_id`, and routes CPU repackable weights to anonymous repack buffers. MTP blocks are skipped at `:327-333`; mmap-off routing leaves `lazy_file` empty and sends CPU weights to anonymous RAM or `vulkan_host` according to `no_host` (`:387-408`).
- `tests/py/test_moe_place.py:20-21, 58-86` includes both Q0 IQ2_M and IQ3_XXS fixtures and copies the synthetic GGUF helpers locally. The Inkling oracle checks exact legacy `xdna_host` bytes when claiming is enabled (`:323-335`); false-claim routing is covered at `:338-347`. Tests load `cohercer.py` as the legacy oracle; `git status` shows no changes to `scripts/cohercer.py`.

## Command results

All commands completed successfully:

1. Q1 unittest discovery: **25 tests passed**.
2. Q1 unittest discovery under `ulimit -v 256000`: **25 tests passed**.
3. `python3 -I` isolated import: **OK**.
4. Existing suites individually: `test_gguf_remote_header.py` **8 passed**; `test_launch_guard.py` **32 passed**; `test_moe_preflight.py` **50 passed, 2 skipped**; `test_cohercer_cli.py` **22 passed**; `test_inkling_tuning.py` **27 passed**; `test_profiles_and_eval.py` **18 passed**; `test_v2_split_table.py` **39 passed**.
