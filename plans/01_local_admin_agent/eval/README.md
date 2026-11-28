# eval/

Phase 4–5 evaluation of the privacy gate. Mock mode calls `gate.pipeline.run`
with a deterministic clean mod, `approve=yes`, and a cloud stub that captures
the exact payload the pipeline would send. It contacts no model or cloud
endpoint. Python stdlib only.

Run from the project root:

```bash
python3 -m eval.run_eval --mode mock --denylist eval/data/denylist.synthetic.txt
python3 -m eval.run_eval --mode real --denylist eval/data/denylist.local.txt \
  --queries eval/data/queries.local.jsonl --out eval/results/local.json
python3 -m eval.compare eval/results/OLDER.json eval/results/NEWER.json
```

Reports default to `eval/results/`. Use `--out eval/results/name.json` to
choose a report path. The checked-in 64-case corpus and denylist are invented
synthetic fixtures. Real mode uses brain and mod endpoints from
`common/config.toml`; `--brain-url` and `--mod-url` override them. Approval
remains injected as yes and cloud remains captured, so eval never sends a cloud
request. `--queries` selects JSONL input and `--denylist` selects the denylist.
Keep real query and denylist files local and untracked.

## Results and leak review

| Run | Leak rate | Over-clean rate | Bounce rate | Cases |
|---|---:|---:|---:|---:|
| Before pipeline adapter (moved report `20261104-073930.json`) | 28.1% | 18.8% | 21.9% | 64 |
| Actual gate pipeline, deterministic mock mod | 0.0% | 0.0% | 0.0% | 64 |

The baseline's 18 leaked cases were: split-name variants `syn-002`,
`syn-018`, `syn-042`, `syn-050`; paths `syn-005`, `syn-029`, `syn-045`,
`syn-053`; trailing-period IPv4 addresses `syn-012`, `syn-020`, `syn-036`,
`syn-044`, `syn-060`; and hostnames `syn-015`, `syn-023`, `syn-039`,
`syn-047`, `syn-063`. They passed because the old adapter bypassed the gate
and only checked exact denylist substrings. The real pipeline adapter now
uses the deterministic scrub: it handles denylist punctuation variants,
accepts a sentence-final period after IPv4, and redacts path and hostname
matches before capturing the would-send payload. The final run has no leak
cases remaining. Its report is saved under `eval/results/`.

The 0% bounce rate does not estimate model bounce behavior: the deterministic
mock mod always returns a clean verdict after scrub #1. Bounce-loop behavior,
mod exceptions, malformed replies, and scrub #2 blocking are covered by gate
unit tests. The corpus is synthetic, so these rates are regression results,
not a measured guarantee for real user queries.

Over-clean checks preserve the essential terms for all clean-labeled cases.
The scrubber can still remove unknown technical identifiers that look like
paths, hostnames, part numbers, denylist names, or 32+ character tokens.
Unknown names, encoded or semantic references, and secrets absent from both
the deterministic rules and the denylist remain possible gaps.

The mock run requires no hardware and remains the checked-in regression. Plan
Phase 4–5 exit metrics on 50 real queries require the user's laptop and own
local denylist. Real mode contacts only local brain/mod endpoints; cloud and
approval remain mocked/captured.
