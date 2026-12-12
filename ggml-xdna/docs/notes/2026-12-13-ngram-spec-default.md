# n-gram speculation: cohercer option and qwen4 default (from run 20)

Run 20 (`docs/results/2026-12-13/20-L2b-real-trace`, raw results gitignored) measured `--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64` on qwen4-35b against a real agent trace: **1.21x aggregate decode** (16.30 to 19.73 t/s), 53% draft acceptance, 0 guard trips, worst per-row 0.79x (low-acceptance rows pay a verify tax). MTP wins nothing on this machine (`2026-12-13-MTP-32k.md`), so the two are mutually exclusive.

## cohercer

* `--ngram-spec` / `--no-ngram-spec` (`serve`, `preflight`) and preset key `ngram_spec`; **default on for `qwen4-35b` only**.
* Emits exactly `--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64` (the values of llama.cpp's own `--spec-default`, `common/arg.cpp:4851`).
* `--ngram-spec` with `--mtp`, a preset `mtp_experts_cpu`, or a passthrough `draft-mtp` is an error. `--mtp` alone just turns the default off, with a notice.
* Any user `--spec-*` argument or `LLAMA_ARG_SPEC*` variable wins: the preset default stays off and cohercer adds no `--spec-*` flag (llama-server accumulates `--spec-type`, so ours would run on top of theirs). An explicit `--ngram-spec` adds only the flags the user left out; `--spec-default` counts as ngram-mod with 24/48/64.
* Support detection mirrors `--cache-ram`: `common/arg.cpp` of the tree above the binary must carry `--spec-ngram-mod-n-match` and so must the built `llama-server`/`libllama-common.so` (the executable alone has no flag spellings). Unsupported: the default is skipped with a notice; an explicit `--ngram-spec` is an error.
* Plan JSON: top-level `ngram_spec` (`enabled`, `source`, `supported`, `spec_type`, `n_match`, `n_min`, `n_max`, `emitted_args`, `user_spec_flags`, `pool_bytes`, `charged_bytes`, `notice`).

## Memory charged

From `~/llama.cpp-qwen4` (read only): `common_speculative_impl_ngram_mod` builds one `common_ngram_mod` of `4*1024*1024` `int32_t` entries (`common/speculative.cpp:2584`, `common/ngram-mod.h`): **16 MiB**, one per server regardless of slots. Speculative rollback adds `slot.spec_ckpt`, one checkpoint-sized buffer per slot (63.8 MiB for qwen4exp), held even with `--ctx-checkpoints 0`. Both are added to every row's `anon_need` in the preflight (`spec_host_bytes`, `spec_checkpoint_bytes`, `spec_total_bytes` in the report), about **80 MiB** of host RAM at one slot; `ngram_spec.charged_bytes` counts only these host bytes. The recurrent-state sizing also takes the speculation depth (`spec_n_max`, now 64 with ngram-mod; qwen4exp is an rs_replay arch, `speculative.cpp:3048`): +0.7 MiB per checkpoint, and about +109 MiB of `gtt_need` at the same N (RS buffers), which the guard charges to GTT. Row 20's own telemetry agrees in size: arm B peak `smaps.anon` 1.843 vs 1.782 GiB (+61 MiB), peak GTT +124 MiB, matching the host (~80 MiB) and GTT (~109 MiB) charges in size.
