# Transcript trace converter review

**Verdict: fix first.** The requested unit tests pass, and the generated local trace did not match the scanned secret or personal identifier patterns. The default redactor still has straightforward gaps, and the row ranking does not measure the context replay actually uses for n-gram speculation.

## Findings

### P1 — Default redaction misses bearer tokens and private-key blocks

`redact_text()` covers email, selected token prefixes, long hex/base64 runs, and the current home path. It has no bearer-token pattern and no private-key-block handling. Private key bodies may contain lines shorter than the base64 threshold, and the PEM delimiters themselves are not removed. A transcript containing either form can therefore put credentials into a default trace. Add explicit patterns and synthetic tests before treating redaction as a privacy boundary. `--no-redact` is an intentional opt-out, but this finding applies with the default enabled.

The requested scan of the generated local trace found **0** matches for emails, `sk-` tokens, GitHub tokens, AWS access keys, Slack tokens, bearer tokens, private-key blocks, long hex, long base64, the home path, and username-like path components. This is a count-only result; no trace values are included here.

### P1 — Overlap ranking does not measure replay-time speculative reuse

The converter ranks rows using repeated 24-grams between the prompt and a stored reference target. `replay.py` ignores `target` and the overlap metadata: it sends only `prompt` and a command-line `--n-predict` value. The row-level `n_predict` is also not used by replay. For generated row 12, the stored score is 0.354839 (11 repeated target 24-grams out of 31), but those target tokens are not supplied to the model as a continuation. The target is plain assistant text rather than a structured Edit call; it has 54 whitespace tokens, 28 shared prompt tokens, and five distinct matching 24-grams. This is evidence of reference-output overlap, not evidence that the model will generate or reuse that continuation.

For a speculative-decoding trace, select on repeated n-gram prefixes and their available continuations inside the actual prompt/context, using the same tokenization and n-gram size as the lookup implementation. Then inspect replay generations or acceptance/copy statistics. A target-overlap score can remain descriptive metadata, but should not be presented as the replay workload’s speculation rate. The example criterion “Edit.old_string appears in an earlier Read result” is useful for auditing an edit-style row, but row 12 is not such a row.

### P2 — Prompt rendering is a textual transcript, not a chat transcript

`/completion` receives role labels and inline tool-use/result text as a raw prompt, with no final assistant-generation prefix. The default chat endpoint wraps that entire transcript string as one `user` message. Both formats can condition a model, but neither reproduces the original assistant/tool message boundaries; the chat path especially asks the model to treat the transcript as user-supplied text. Results should be described as raw-transcript prompting unless the converter emits real `messages` and replay uses them.

### P2 — Large and non-text transcript content is not bounded consistently

Tool results are truncated only after `_tool_result_text()` has flattened their full content, and `parse_transcript()` reads and splits the entire file in memory. A very large event or transcript can therefore consume substantial memory before the character limits apply. Image and other non-text blocks are silently omitted; this loses context for turns depending on them. The parser also does not use sidechain/agent metadata, so assistant events from subagents can be ranked alongside the main conversation without their originating context. Add size limits before flattening and an explicit policy for non-text and sidechain events if these transcripts are in scope.

## Output-path guard

The guard resolves the output path before walking its ancestors for `.git`. This covers relative paths, symlinked output paths, nested repositories, and worktree `.git` files/directories. `--allow-in-repo` explicitly bypasses the guard. The existing tests cover a basic in-repository refusal and explicit override, but do not exercise the symlink, relative-path, or nested-repository cases.

## Verification

Ran the requested command from `ggml-xdna`:

```text
python3 -m unittest tests.py.test_agent_trace_from_transcript tests.py.test_agent_trace_replay
Ran 39 tests in 4.548s
OK
```
