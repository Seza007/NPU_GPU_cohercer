# WP-Q2 Hybrid KV and State Model Review

**Verdict: PASS**

Reviewed `scripts/hybrid_kv.py` and `tests/py/test_hybrid_kv.py` against WP-Q2 (§5, plan lines 386–399) and Round 4 Micro-Fix #3 (signoff lines 23–36, 74–75). No source or test files were modified.

## Findings

- `estimate(meta, ctx, kv_type, n_seq_max, ubatch, spec_n_max=0)` returns integer-valued `kv_bytes`, `indexer_bytes`, `recurrent_bytes`, `ple_conv_bytes`, and `attn_layers`. Implementation converts computed KV totals using `int(math.ceil(...))`; recurrent and PLE byte counts are integral F32 products. Extra integer summary keys are `recurrent_layers`, `indexer_layers`, `ple_layers`, and `total_bytes` (`hybrid_kv.py`, return block lines 437–447).
- The line-cited formulas were checked against the local `~/llama.cpp-inkling/src` checkout. Hybrid indexer setup is at `llama-memory-hybrid-idx.cpp:52–71`; trunk recurrent F32 and `rs_size` at `llama-model.cpp:3151–3156`; recurrent dimensions and PLE state at `llama-hparams.cpp:208–289`; recurrent and PLE tensor shapes at `llama-memory-recurrent.cpp:107–148`; attention K/V allocation at `llama-kv-cache.cpp:209–235`; Qwen4exp pooling and recurrence interval at `models/qwen4exp.cpp:81,151–158`.
- **R4 Micro-Fix #3 confirmed:** indexer cache is K-only. `llama-memory-hybrid-idx.cpp:62–64` sets both MLA dimensions; `llama-hparams.cpp:313–317` makes `is_mla()` true; `llama-kv-cache.cpp:163,230–235` then sets `has_v = false` and creates no V tensor. `type_v` is passed to the constructor, but allocates no V tensor. The Qwen4exp head and pooling setup is at `models/qwen4exp.cpp:81` and `llama-memory-hybrid-idx.cpp:53–56`. Tests assert exactly 89,128,960 bytes (0.0830078125 GiB) at 32k q8_0 and zero V cache; 128k and f16 spot values also match.
- Both Qwen4 IQ2_M and IQ3_XXS fixtures are tested with `attn_layers == 10`. The expected 32k q8_0 attention KV and K-only indexer values match exactly and fall within the requested tolerance. Recurrent state is checked against the exact formula and within 5% of 62.8 MiB; `n_seq_max=4` is checked as exactly four times the single-sequence result. Dense fixtures compare `kv_bytes` byte-for-byte with `cohercer.compute_kv_cache_bytes` and assert zero indexer, recurrent, and PLE bytes.
- Module imports only standard-library modules (`math`, `typing`) and contains no import-time I/O. Isolated import succeeded. `git status --short -- scripts/cohercer.py` returned no output, so the script is unmodified.

## Requested command outputs

1. `python3 -W error::ResourceWarning -m unittest discover -s tests/py -t . -p 'test_hybrid_kv.py'`

   ```text
   ..........
   ----------------------------------------------------------------------
   Ran 10 tests in 0.023s

   OK
   ```

2. `(ulimit -v 256000 && python3 -W error::ResourceWarning -m unittest discover -s tests/py -t . -p 'test_hybrid_kv.py')`

   ```text
   ..........
   ----------------------------------------------------------------------
   Ran 10 tests in 0.023s

   OK
   ```

3. `python3 -I -c "import sys; sys.path.insert(0, 'scripts'); import hybrid_kv; print('OK')"`

   ```text
   OK
   ```
