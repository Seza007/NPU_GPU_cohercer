# X20 Review M1 — model modes

## Verdict: PASS

No fixes were needed. The working tree remains uncommitted; unrelated edits were left intact.

## Findings

| Severity | File:line | Scenario | Finding / fix |
|---|---|---|---|
| None | `ggml-xdna/scripts/cohercer.py:2412` | Built-in `27b` / `9b` modes | Routing uses the preset's explicit `moe: False`, so MoE preflight is skipped and the dense memory check remains active (unless `--force` or dry-run). Verified by code-path tests. |
| None | `ggml-xdna/scripts/cohercer.py:2447` | `inkling` mode | MoE preflight is run; dense memory check is skipped. Verified by code-path tests. |
| None | `ggml-xdna/scripts/cohercer.py:347` | Unknown explicit model | Header detection falls back to `expert_count`, then expert tensor names; unreadable headers return dense mode. A selected preset remains authoritative when paired with an explicit `--model`, matching the owner decision that known modes are tuned modes. |
| None | `ggml-xdna/scripts/cohercer.py:2291` | Explicit `--n-cpu-moe` on a dense mode | The value is validated and passed to llama-server, while no MoE preflight runs. |
| None | `ggml-xdna/scripts/cohercer.py:2349` | `--strict-preflight`, `--force`, `--dry-run` on MoE | A non-fitting report refuses only for a real strict serve without force. Force suppresses refusal; dry-run reports the estimate without refusing. |

## Verification

- `python3 -m py_compile ggml-xdna/scripts/cohercer.py`: passed.
- `python3 -W error::ResourceWarning -m unittest discover -s tests/py -v`: **247 tests passed**, 0 failed. No pre-fix test run was supplied or performed, so a before count is unavailable; after count is 247.
- `./cohercer serve --help`: passed; lists `27b`, `9b`, and `inkling` mode descriptions.
- `./cohercer serve --preset inkling --dry-run`: passed (exit 0); selected llama.cpp-inkling and build-v3, calculated the MoE estimate, and printed a dry-run command without starting a process.
- `./cohercer serve --preset 27b --dry-run`: passed (exit 0); selected Qwen 27b, API v2 backend, and the dense profile. The configured external model directory was mounted and the GGUF resolved.

### Trimmed dry-run outputs

```text
inkling: MoE preflight; estimate does not fit, warning only
backend: .../ggml-xdna/build-v3/libggml-xdna.so
CMD: .../llama.cpp-inkling/build/bin/llama-server ... Inkling-2-Mini-UD-Q4_K_M.gguf ...
cohercer serve --dry-run (no process started, state_dir untouched)

27b: dense dry-run
GGML_XDNA_PROFILE=qwen38-27b
backend: .../ggml-xdna/build/libggml-xdna.so
CMD: .../llama.cpp/build/bin/llama-server ... Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf ...
```
