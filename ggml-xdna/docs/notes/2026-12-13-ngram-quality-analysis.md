# ngram-mod quality: what row 24 does and does not show

Source: `docs/results/2026-12-13/24-ngram-DM1-large` (raw, gitignored) plus private trace artifacts, deleted after checking. Only row ids (`json_2`, `trace_N`: synthetic), positions, token-id comparisons and numbers appear here; no prompt or output text. Arms: A = baseline, A2 = baseline repeat, B = `ngram-mod` 24/48/64. Verifier = `compare_logprobs.py argmax-check` on fresh baseline verifier instances (`A_verify`; A2 trace completed on resume with `A_verify_resume`), one `n_predict=1` request per generated token with `cache_prompt: true` (`compare_logprobs.py:735-743`). A2 trace verification completed on resume after the ADATA volume was remounted read-only.

## 1. Where the 6 clear errors sit

Counts: clear (margin > 0.5) non-argmax tokens, B = 6 (D-M1 2, trace 4), A = 1, A2 = 1 (D-M1 1, trace 0), all out of 7168 tokens per arm.

| # | row | position | margin | first B-vs-A divergence in that row | acceptance of that row (accepted/drafted) |
|---|---|---:|---:|---:|---|
| 1 | `json_2` | 83 | 1.040 | 55 | 10/64 |
| 2 | `json_2` | 214 | 0.530 | 55 | 10/64 |
| 3 | `trace_6` | 80 | 0.890 | 78 | 1/64 |
| 4 | `trace_6` | 94 | 0.539 | 78 | 1/64 |
| 5 | `trace_29` | not recorded | not recorded | 31 | 47/88 |
| 6 | `trace_39` | not recorded | not recorded | 32 | 86/120 |

Baseline clear errors: `code_1` pos 123, margin 0.552 (A) and 0.591 (A2). Both baseline arms flag the same token; B's text is identical to A there and B's pass flagged nothing (see section 3).

**Inside or right after an accepted draft run: cannot be determined.** What the data records:

* `first_offending` keeps only the first 10 offenders per label, so positions for #5 and #6 are lost (only per-row counts survive in `per_row_trace_B.json`). Recovering them needs a rerun of `argmax-check` on the trace rows (server, SSD mounted).
* Draft acceptance is recorded per request only (`draft_n`, `draft_n_accepted` in the timings, and one `print_timing` aggregate line per request in the server log). The per-step line `accepted N/M draft tokens` is printed only when `trace > 0` (`tools/server/server-context.cpp:4945`, `4973`), which was off (no such lines in the server log). So there is no per-position accept flag, and the draft start offset inside a row is unknown. The prompt token ids are not stored either, so the ngram-mod drafts cannot be replayed offline from the saved files.

What can be said from token ids alone (B generation vs A generation, same prompts; A and A2 are token-identical in all 48 rows):

* B diverges from A in 17 of 48 rows (D-M1 4/8, trace 13/40). Until its first divergence B's text equals A's.
* At the first divergence the B token is non-argmax in every listed case (8 of 8 visible: `json_2` 55, `prose_2` 249, `math_2` 153, `trace_5` 28, `trace_6` 78, `trace_7` 123, `trace_10` 118, `trace_17` 98), the verifier's top-1 equals A's token, and the margins are 0.075, 0.342, 0.018, 0.014, 0.481, 0.095, 0.281, 0.049. All below 0.5: near-tie flips.
* The four located clear errors all come after the row's first divergence (+28, +159, +2, +16 tokens), i.e. in text that no longer follows the baseline path. For #5/#6 the rows diverge at 31/32; whether the clear error is the divergence itself is unknown, but a divergence token with margin > 0.5 would be new (none of 8 visible is).
* All 6 clear errors are in rows that drafted (`draft_n > 0`). Acceptance in those four rows is 1.6%, 15.6%, 53.4%, 71.7%: not concentrated at low acceptance.

## 2. Is it significant?

* Clear errors, 6 vs 1, equal exposure. The illustrative token-level exact binomial calculation (7 events, H0 p = 0.5) gives P(B >= 6) = 8/128 = **0.0625 one-sided, 0.125 two-sided**, assuming independent token outcomes. Clear errors cluster by row, and verifier order/cache effects are observed, so this is not a calibrated significance test. Against the A2 repeat on D-M1 only it is 2 vs 1 vs 1: nothing.
* All non-argmax tokens, 29 vs 11: one-sided exact binomial 0.0032. Rows with any non-argmax token: B 16 vs A 4 (one-sided 0.0059). Tokens are not independent (B's flips cluster after a divergence: all 29 B non-argmax tokens sit in the 17 diverging rows; the 31 identical rows hold 0), so these p-values overstate.
* The checker is not a stable oracle. 31 rows have B text identical to A text. On exactly those tokens the verifier pass for A reports 8 non-argmax (1 clear) and the pass for B reports 0 (rows `code_1` 3 vs 0, `code_2` 3 vs 0, `trace_0` 2 vs 0). `trace_6` pos 63 is a B-pass non-argmax (margin 0.017) before B's first divergence at 78, where the A pass reports 0 for the same tokens. Same server, same token sequences, different answers: verifier output depends on pass order/cache state (prompt-cache reuse and prompt batch splits are the first suspects; not isolated). So the floor on this metric is not what A-vs-A2 shows (A and A2 agree, probably because both were verified in the same fixed order after B), and the margins of two B clear errors (0.530, 0.539) sit with the baseline's own noisy one (0.552, 0.591). Only #1 (1.040) and #3 (0.890) clearly exceed it.
* 11 rows never drafted (`draft_n = 0`) and 2 of them still diverge from A (`prose_2` at 249, `math_2` at 153; flags are the only difference, dry-run argv diff is just the `--spec-*` set). So some divergence needs no accepted draft: merely running the speculative-enabled server perturbs plain decode. Draft rows diverge 15/37 vs 2/11 for non-draft rows (Fisher one-sided 0.158: not distinguishable).
* Exploratory, post hoc, uncorrected: the 6 rows that drafted exactly one block (`draft_n = 64`: `json_2`, `trace_6`, `trace_10`, `trace_14`, `trace_17`, `trace_22`) diverge 5/6 vs 10/31 for other draft rows (Fisher one-sided 0.031). Two of the four clear-error rows (`json_2`, `trace_6`) are in this group and hold 4 of the 6 clear errors. A single 64-token block with low acceptance means a partial-accept rollback (section 4), so this is a lead, not a finding.

**Verdict on evidence:** weak. Direction is consistently against ngram-mod (more diverging rows, 29 vs 11 near-tie flips, 6 vs 1 clear) but the clear-error excess is 0.0625 one-sided and the verifier shows run-to-run noise of the same size as the baseline's own clear error. It does not establish a defect; it also cannot show the contract is met, and the contract is the gate, so the default stays off.

## 3. Why accepted tokens could differ from one-at-a-time decoding (`~/llama.cpp-qwen4`, read only)

Path for `--spec-type ngram-mod` at temperature 0:

1. Draft: `common/speculative.cpp:2630-2680` (`draft_one`). Looks up up to `n_max` tokens in the hash table (`mod.get`, 2663) keyed by the last 24 tokens; table `common_ngram_mod mod` at 2561. The drafter fills no probabilities, so drafts are plain guesses.
2. Verification batch: `tools/server/server-context.cpp:662-683` adds `[sampled, d1..dk]` (up to 65 rows) as one decode; logits are read from every row.
3. Accept: temp 0 means `use_spec_rejection()` is false (`596-598`), so `4930` calls `common_sampler_sample_and_accept_n` (`common/sampling.cpp:698-731`): sample (greedy) at row i, accept draft i iff equal, on first mismatch keep the target's own token and stop. This is exact match against the argmax of the batched logits. No logic path accepts a token the batched pass did not rank first.
4. Partial accept on this hybrid (recurrent) model: `server-context.cpp:4935-4964`. `n_rollback > 0` and `use_ckpt_tgt` (ngram-mod leaves `n_rs_seq` at 0, so any draft longer than 0 uses the checkpoint) restore `slot.spec_ckpt` (`ckpt.load_tgt`, 4957), rewind the KV and sampler, and set `spec_is_replay`. The accepted prefix plus the target's correction token become the next "draft", re-decoded in a batch of a different length. `server_accept_replay` (`73-93`) force-accepts the earlier tokens (it discards its own re-sample) and takes only the last token from the replay logits.
5. Full accept: no restore; the recurrent state advances through all drafted rows.

Reasons the result can differ from one-token decoding:

* **Numerics (most likely, not proven here).** Each accepted token is the argmax of logits computed in a 65-row (or replay-length) batch; the baseline decodes one row at a time. Different batch shapes select different kernels and accumulation orders (matmul vs matvec, MoE expert matmul, recurrent update over several rows), and an IQ2_M model with fp16 paths has little headroom. A near-tie then flips. This matches the margins at first divergence (all < 0.5, 8 of 8 visible) and it is not a bug, but it means ngram-mod is not output-exact on this GPU, unlike the textbook guarantee. The same mechanism applies to the 4 replay-path tokens after a partial accept (replay uses a third batch shape).
* **Greedy chaos.** After one flip B's context differs from A's, so later "errors" are measured on a different continuation; one flip can produce several non-argmax tokens (e.g. `trace_6`: 4 in a row with 1 accepted draft token).
* **Rollback/replay logic (not ruled out).** The restore path is the only place a recurrent state could be wrong rather than merely rounded differently: a state not restored exactly would make later tokens drift by more than rounding, which would look like clear errors (0.89, 1.04) a few tokens after a near-tie. I read it (4935-4964, `server_accept_replay`) and found no mismatch, but I could not run it. Falsifiable test for later: log `accepted N/M` (`LLAMA_TRACE=1` sets `trace`, `server-context.cpp:1143`, `1596`) plus per-step output, then compare tokens after a partial accept against a one-token run with the verifier pass order fixed.
* **Not a cause:** drafter quality. A wrong draft is rejected by step 3; ngram-mod's own low-acceptance reset (`speculative.cpp:2714-2723`) only turns drafting off.

## 4. Follow-ups that would settle it

1. Rerun the trace `argmax-check` for B with `first_offending` uncapped (or per-token output) to recover positions of #5/#6, and run trace A2.
2. Fix the verifier order effect (A, B, A2 interleaved per row, or restart/clear cache between passes) so the baseline floor is measured the way B is.
3. Run B with `LLAMA_TRACE=1` to get per-step acceptance and test "clear errors cluster right after a partial-accept replay".
4. Add a drafting-free arm (ngram-mod enabled with a match length that never hits, or `--spec-ngram-mod-n-min` above `n-max`) to separate "server in spec mode" numerics from accepted-draft effects; 2 of 11 non-drafting rows already diverged.

## 2026-12-13 update: A2 trace verification completed

The resumed `A_verify_resume` pass ran on commit `7f78936` with ngram disabled and an identical baseline `llama_argv` to the first verifier. It teacher-forced all 40 × 128 A2 trace tokens at `--n-probs 20`; the check completed with `margin_filter_complete = true`, zero non-argmax tokens, and zero clear tokens. The A2 combined total is therefore 8 non-argmax and 1 clear out of 7,168, unchanged in the aggregate counts above. The illustrative token-level 6-vs-1 calculation remains `p = 0.0625` one-sided under an independence assumption; row clustering and verifier order/cache effects prevent treating it as calibrated significance. Follow-up 1 is partially complete: A2 trace is done, while uncapped B trace positions for clear errors #5/#6 remain unrecorded. See the [large-run note](2026-12-13-ngram-DM1-large.md) for the completed arm table and resume telemetry.
