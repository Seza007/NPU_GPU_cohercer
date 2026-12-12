# Review: MTP D-M1 log-probability comparison

Reviewed commit: `865f1eb558944372c0ac09898816f1763375fda4`

Verdict: **Fix first** before treating `non_argmax_rate_margin_gt_0_5` as the D-M1 gate. The llama.cpp request/response integration is otherwise aligned with the checked server source.

## Findings

### [P2] Top-N omissions disappear from the non-near-tie denominator

In `argmax_check`, a generated token absent from the returned top-N receives `margin = None` and is omitted from both `margin_gt_0_5` and `non_argmax_margin_gt_0_5` (lines 742-766). It is still counted as non-argmax in the all-token statistics. With the default `n_probs=5`, omitted tokens are likely to be substantial errors, not near-ties. The top-1 and lowest returned log-probabilities can also establish a lower bound on their margin: if `top1_logprob - lowest_returned_logprob > 0.5`, any token outside that top-N has a margin above the gate threshold. Excluding such tokens can make the filtered rate look better and bias the gate. Include omitted tokens when this lower bound exceeds 0.5; otherwise report them as unknown and make the filtered rate explicitly incomplete, or request enough probabilities to determine the threshold classification.

## Server-source checks

- `/completion` accepts `n_probs`; its non-OpenAI response uses `completion_probabilities`, each entry has `top_logprobs` with `{id, logprob}` items, and `post_sampling_probs` changes these to `top_probs` with `{id, prob}`. The script requests the default pre-sampling form and its parser handles those exact fields. `return_tokens: true` yields generated IDs in `tokens` only; prompt IDs are not included. See `tools/server/server-task.cpp` and `tools/server/server-context.cpp` in `~/llama.cpp-qwen4`.
- `/tokenize` accepts `content` and `add_special`. The script sets `add_special: true`; plain-string completion tokenization also calls the tokenizer with special-token parsing and special-token addition enabled. When completion receives the numeric token array used by `argmax-check`, the server appends those IDs directly and does not add BOS again. Therefore the prefixes match for plain prompts when both servers use the same tokenizer/vocabulary. The MTP and baseline servers are separate, so this depends on that same-vocabulary deployment assumption.
- `timings` includes `draft_n` and `draft_n_accepted` when at least one token was drafted; those keys are absent when the draft count is zero. `generate` preserves the complete timings object.
- The margin sign is correct: `logp(top1) - logp(generated)` is nonnegative for a returned candidate, and `> 0.5` excludes near-ties. Tokens outside top-N are necessarily non-argmax, but their exact margin is unavailable; the lower-bound issue is the finding above.
- `argmax-check` makes one sequential `/completion` request per generated token and sets `cache_prompt: true`. The server documents prefix KV reuse for this option; reuse is best-effort (slot/cache availability and batching can affect it), so this is linear in request count and may still be expensive for long generations, but is a reasonable correctness-first method.

No files other than this review report were changed.
