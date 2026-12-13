# n-gram speculation: cohercer option and qwen4 default (from run 20; default reverted, see bottom)

> **Update 2026-12-13: the qwen4 default described below was reverted to off.** `--ngram-spec` is now an explicit opt-in. See "Default reverted (row 24)" at the end.

Run 20 (`docs/results/2026-12-13/20-L2b-real-trace`, raw results gitignored) measured `--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64` on qwen4-35b against a real agent trace: **1.21x aggregate decode** (16.30 to 19.73 t/s), 53% draft acceptance, 0 guard trips, worst per-row 0.79x (low-acceptance rows pay a verify tax). MTP wins nothing on this machine (`2026-12-13-MTP-32k.md`), so the two are mutually exclusive.

## cohercer

* `--ngram-spec` / `--no-ngram-spec` (`serve`, `preflight`) and preset key `ngram_spec`; **default was on for `qwen4-35b` only; reverted to off, see the last section**.
* Emits exactly `--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64` (the values of llama.cpp's own `--spec-default`, `common/arg.cpp:4851`).
* `--ngram-spec` with `--mtp`, a preset `mtp_experts_cpu`, or a passthrough `draft-mtp` is an error. `--mtp` alone just turns the default off, with a notice.
* Any user `--spec-*` argument or `LLAMA_ARG_SPEC*` variable wins: the preset default stays off and cohercer adds no `--spec-*` flag (llama-server accumulates `--spec-type`, so ours would run on top of theirs). An explicit `--ngram-spec` adds only the flags the user left out; `--spec-default` counts as ngram-mod with 24/48/64.
* Support detection mirrors `--cache-ram`: `common/arg.cpp` of the tree above the binary must carry `--spec-ngram-mod-n-match` and so must the built `llama-server`/`libllama-common.so` (the executable alone has no flag spellings). Unsupported: the default is skipped with a notice; an explicit `--ngram-spec` is an error.
* Plan JSON: top-level `ngram_spec` (`enabled`, `source`, `supported`, `spec_type`, `n_match`, `n_min`, `n_max`, `emitted_args`, `user_spec_flags`, `pool_bytes`, `charged_bytes`, `notice`).

## Memory charged

From `~/llama.cpp-qwen4` (read only): `common_speculative_impl_ngram_mod` builds one `common_ngram_mod` of `4*1024*1024` `int32_t` entries (`common/speculative.cpp:2584`, `common/ngram-mod.h`): **16 MiB**, one per server regardless of slots. Speculative rollback adds `slot.spec_ckpt`, one checkpoint-sized buffer per slot (63.8 MiB for qwen4exp), held even with `--ctx-checkpoints 0`. Both are added to every row's `anon_need` in the preflight (`spec_host_bytes`, `spec_checkpoint_bytes`, `spec_total_bytes` in the report), about **80 MiB** of host RAM at one slot; `ngram_spec.charged_bytes` counts only these host bytes. Review correction (2026-12-13): an earlier draft also charged ngram-mod's draft depth (64) to the recurrent-state sizing, adding about 109 MiB of `gtt_need`. That was wrong: llama.cpp enables recurrent replay (`n_rs_seq`) only for draft-model types such as draft-mtp (`common/common.h` `need_n_rs_seq()`), so ngram-mod leaves `n_rs_seq` at 0 and the preflight now charges no GTT for it. Row 20's arm B showed peak `smaps.anon` 1.843 vs 1.782 GiB (+61 MiB) and peak GTT +124 MiB; the anon delta is in line with the host charge, while the GTT delta is not explained by recurrent state and is left unattributed (single run, inference only).

## Default reverted (row 24, 2026-12-13)

Row 24 (`docs/results/2026-12-13/24-ngram-DM1-large`, raw results gitignored) ran the `bench/v3/moe/mtp_dm1/compare_logprobs.py` quality contract on ngram-mod (arm B) against the plain baseline (arm A, repeated as A2 on the MTP D-M1 set): 8 D-M1 prompts x 256 plus 40 private-trace rows x 128 = 7168 greedy tokens per arm, `argmax-check` at `--n-probs 20` (`margin_filter_complete = true`).

* Clear (margin > 0.5) non-argmax tokens: **ngram 6 / 7168 (0.084%) vs baseline A 1 / 7168 (0.014%)**. D-M1 alone: ngram 2, A 1, A2 1. Trace alone: ngram 4, A 0 (A2 trace check never ran; ADATA unmounted).
* All non-argmax tokens: ngram 29 vs A 11.
* The contract needs candidate <= baseline, so it **fails**. It is not proven either way (see `2026-12-13-ngram-quality-analysis.md`: 6 vs 1 is not significant, p = 0.0625 one-sided exact, and the checker itself is noisy), but a speed default must pass its quality gate, and the evidence leans the wrong way.
* The KL "within_noise_floor = true" in row 24 is uninformative: `capture` teacher-forces at `n_predict = 1` and never runs the drafter (docstring), and A-vs-B KL equals A-vs-A2 KL exactly.

Change: preset `qwen4-35b` has `ngram_spec: False`. Unchanged: `--ngram-spec` still emits `--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64`, charges the same memory (16 MiB table + one rollback checkpoint per slot), and conflicts with `--mtp`; `--no-ngram-spec` and user `--spec-*` passthrough behave as before; `--cache-ram 512`, `--ctx-checkpoints 8` and the launch-guard fixes are untouched. The opt-in notice now cites the quality result next to the run 20 speedup. Re-enable the default only after a quality check that passes the contract (and a trustworthy noise floor).
