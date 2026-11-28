# memory

RAG index, project state, prompt builder, compaction, and output truncation for the local admin agent.

## Modules

- `embed.py`: OpenAI-compatible `/embeddings` client over stdlib `urllib`, with batching, retry, and timeout. Replies are validated before use: exactly one unique integer `index` per input (returned in index order), and every embedding must be a non-empty, equal-width vector of finite numbers.
- `index.py`: walk directories, chunk code and markdown, embed chunks, store them in SQLite, and run top-k cosine search in pure Python. Features an in-memory vector cache with `Index.warm()` and `Index(..., warm=True)` for pre-warming read-only indexes, fast single-pass cache building over BLOB buffers with `struct.unpack_from`, pre-normalisation at index build time to avoid per-element Python loops, and multi-process cache invalidation via SQLite `PRAGMA data_version` and schema version tracking.
- `state.py`: append-only `project_state.md` API (Decisions, Facts, Failures, Open questions) with a stable summary. Writes hold a persistent `.lock` sidecar, use a unique `mkstemp` file in the target directory, fsync the file, `os.replace` it, then fsync the directory.
- `prompt.py`: build a byte-identical prompt prefix and attach retrieved chunks + conversation.
- `compaction.py`: estimate tokens (optionally through llama-server `/tokenize`), and at ~70 % of `[brain].ctx_size` ask the brain to summarize and extract durable facts.
- `truncate.py`: shrink tool/build logs, keeping head/tail, error/warning matches with context, and deduping repeats.
- `cli.py`: `memory index|search|state ...` commands.
- `slots.py`: save/restore llama-server KV-cache slots.

Index traversal skips `.git`, `node_modules`, `.venv`, `venv`, `build`, `dist`,
`target`, and `__pycache__` directories by default. Include and exclude arguments
are repeatable glob patterns matched against the file's path relative to each
indexed root; a basename pattern such as `*.py` matches at any depth. If include
patterns are supplied, a file must match at least one; any exclude match wins.
Files larger than 10 MiB, symlinks, and binary-looking files are skipped.

## Tests

```bash
python3 -m unittest discover -s memory/tests -t .
```

Tests use a local stdlib `http.server` fake embedding endpoint with deterministic bag-of-words vectors and a synthetic invented project under `tests/fixtures/synthetic_project`.

The 10-question exit test currently checks retrieval against synthetic files and
a deterministic fake embedder. Passing it is not evidence of real-project
answer quality: the remaining Phase 3 exit work is to index the intended project
on the laptop and validate all 10 questions using Embedding-Gemma-300M on the
NPU through the configured embeddings endpoint. No real repositories or model
weights are used by this test suite.

## Plan checkboxes covered

- Phase 3 — Memory and context:
  - RAG index over repos and notes, embeddings on the NPU.
  - `project_state.md` as long-term memory.
  - Stable prompt prefix first.
  - Compaction at ~70 % context.
  - Truncate tool/build output.
  - Optional slot save/restore helpers.
