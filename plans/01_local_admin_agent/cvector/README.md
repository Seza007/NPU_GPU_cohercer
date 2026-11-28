# Phase 5: contrastive control vector

This package implements the Phase 5 checkboxes for synthetic leaky/generic pairs, llama.cpp vector generation and scaled application, plus optional bake-in notes. `pairs.py` deterministically creates 100 invented pairs by default and writes aligned `positive.txt` / `negative.txt` files under `cvector/data/`.

## Use

From the project root:

```bash
python3 -m cvector.pairs --output-dir cvector/data --count 100 --seed 0
bash cvector/make_cvector.sh                 # prints command only
bash cvector/make_cvector.sh --execute       # invokes generator
bash cvector/scale_sweep.sh                  # prints planned commands only
bash cvector/scale_sweep.sh --execute        # runs server/eval commands
```

The generator inputs are one prompt per line and aligned by line number: positive line *n* is contrasted with negative line *n*. `make_cvector.sh` passes them with `--positive-file` and `--negative-file`, writes with `-o`, uses `--method pca|mean`, and adds PCA batch/iteration settings only for PCA. The generated positive question is repeated verbatim at the start of its negative partner; only synthetic identifying context is appended.

Upstream's cvector-generator README shows manually formatted chat-template tokens in an inference example and documents escaped `\n` for multiple logical prompt lines. It does not establish that every model/build requires pre-applied chat templates in the positive/negative files. These fixtures stay plain text. Executable naming (`cvector-generator` vs `llama-cvector-generator`) and special-token handling vary by local build; inspect its help before execution. The scale sweep detects the server's `FILE SCALE` or `FILE:SCALE` syntax at runtime. Use `--control-vector-format two-arg|colon` if the help text is not recognized. Upstream references: [cvector-generator README](https://github.com/ggml-org/llama.cpp/blob/master/tools/cvector-generator/README.md), [common params](https://github.com/ggml-org/llama.cpp/blob/master/common/common.h), and [server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

Scale sweep is dry-run by default. `--execute` starts one `llama-server` process for each scale, waits for its local health endpoint, invokes `eval/run_eval.py --mode real` against the launched server, then stops it. It reads the configured brain endpoint and adjusts it to the selected sweep port. Before launching, it checks that the port is free and exits 2 with `port N already in use; stop the brain service or pass --port` if it is not, so an already-running brain cannot silently be scored. Pass `--denylist PATH` and `--queries PATH` to reuse the same local privacy data as Phase 4. Approval is injected and cloud remains captured even in real mode. Add `--layer-range START END` to target inclusive transformer layers.

Defaults: scales `0.25,0.5,0.75,1.0`; port derived from the brain `base_url` in the active config; control-vector format `auto` (read from `--server --help`); reports written under the repository root at `eval/results/cvector-scale-<scale>.json` (derived from the script's own location, not the current directory). Pass `--out-dir DIR` to write the reports elsewhere. `--help` prints all of these.

## Tests and Phase 5 exit test

The tests cover at least 100 pairs, deduplication/alignment, synthetic-only reserved IPs (`192.0.2.x`) and `.example`/`.invalid` domains, leak markers in every negative, no leak markers in positives, and seeded determinism. Run from project root:

```bash
python3 -m unittest discover -s cvector/tests -t .
```

Phase 5's runtime exit test remains a user hardware/model evaluation: compare the Phase 4 50-query eval at selected scales, and verify leak rate drops without over-clean rate rising. No hardware run is performed here.
