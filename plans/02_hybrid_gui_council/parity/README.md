# `parity/` — Gate `G3` Offline Numerical & Task-Level Parity Harness

Python 3.14 stdlib-only parity suite for Phase 2 of [`plan.md`](../plan.md) (§2 Gate `G3`, §3.6, §4 Phase 2).

## What Gate `G3` Verifies

Before trusting any quantized brain (`UD-Q3_K_XL`, `UD-IQ4_XS`, `UD-Q4_K_XL`, or `FLM` `Inkling-2-Mini-NPU2`) on live desktop workflows, it must pass two **binding** task-level checks and record one **non-blocking** embedding telemetry baseline:

1. **Click-Target Grounding (`>= 98.0%`, i.e. `>= 49/50`):**
   - [`build_synthetic_dataset()`](dataset.py) constructs 50 deterministic, 100% synthetic `1920x1080` desktop screenshots across 5 UI categories (10 each):
     - `browser_navigation`
     - `modal_dialogs`
     - `web_app_forms`
     - `text_editors`
     - `file_manager_toolbar` (explicitly includes `24x24` small toolbar icons to catch quantization grounding degradation)
   - [`score_click_parity()`](scorer.py) checks exact `GuiAction.action` match and `(x, y)` containment inside `case.target_box` (`BoundingBox.contains(x, y)`).

2. **Tool-Call Integrity (`0` regressions across `60` runs):**
   - [`score_toolcall_parity()`](scorer.py) verifies zero schema, tool-name, argument, or execution regressions across 60 runs (`20` attempts x `3` tasks: `ls`, `read`, `edit` matching `brain/toolcall_harness.py`).

3. **Embedding Deviation Regression Canary (Non-Blocking Telemetry):**
   - [`evaluate_embedding_canary()`](scorer.py) tracks `relative_l2_error`, `cosine_similarity`, and `max_abs_error` against CPU `F16` / `UD-Q8_K_XL` reference embeddings.
   - **Why NOT a fixed `cos >= 0.999` adoption gate?**
     For equal-norm embeddings with relative L2 error $r = \|a - b\|_2 / \|b\|_2$:
     $$\|a - b\|_2^2 = \|a\|_2^2 + \|b\|_2^2 - 2\|a\|_2\|b\|_2\cos\theta \implies \cos\theta \approx 1 - \frac{r^2}{2}$$
     At $r = 0.06$ (normal GPU `BF16` vs `FP32` or healthy 4-bit error), $\cos\theta \approx 1 - \frac{0.0036}{2} = 0.9982 < 0.999$. A naive fixed `0.999` cosine gate would falsely veto valid quantized runtimes even when task parity is `50/50`.
   - Instead, `evaluate_embedding_canary()` flags `canary_regression = True` (`canary_passed = False`) **only** when a previously recorded passing `baseline_rel_l2` exists and future firmware/XRT/Mesa/quant updates drift beyond `mean_rel_l2 > baseline_rel_l2 * 1.25`.

## Sequential Offline Golden Generation (`UD-Q8_K_XL`)

Under disk Rule S (`plan.md` §3.2), `UD-Q8_K_XL` (~21.30 GiB) is never loaded concurrently with candidate models and runs offline with `-ot exps=CPU` and no `--mlock`:

- [`generate_golden_targets()`](golden.py) runs an injectable `predictor(case)` over the 50 cases, writes the JSON manifest (`golden_q8_50.json`), and optionally deletes a temporary model file only if `delete_model_after` resolves inside a safe temporary directory.
- [`load_golden_targets()`](golden.py) reloads and validates the manifest via `common.gui_schemas.GuiAction`.

## Running Offline Verification

```bash
# Run CLI in fully offline deterministic mock mode
python3 -m parity.run_parity --mock --candidate-quant UD-Q3_K_XL

# Run unit tests
python3 -m unittest discover -s parity/tests -v
```
