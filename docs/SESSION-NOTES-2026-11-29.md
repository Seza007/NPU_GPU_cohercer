# Session notes — 2026-11-29

## Goal

Run Inkling 2 Mini on the AMD XDNA NPU with Vulkan GPU support under roughly 24 GB RAM. The session advanced routing tests, cohercer model modes, preflight, harness work, and Vulkan NVFP4 scale support. The end-to-end goal remains **unverified**: no accepted evidence yet establishes useful NPU dispatch, quality, and placement together under the memory limit.

## Repository checkpoint

- Working branch: `dev/inkling2-npu-2026-11-29`; checkpoint HEAD was `f7f6e3f` (`wip(inkling2): checkpoint plan-v2 work — XDNA hardening, W3 tests, harness, model modes`).
- Raw benchmark logs are gitignored and treated as regenerable artifacts.
- Historical baseline evidence is mixed: `BASELINE.md` contains an audit noting controlled runs absent, and later measured single-run data. Do not treat those small-repeat results as the plan’s controlled three-run P0 baseline.

## Landed/accepted work and status

- **D2d cache fixes (X14): done/accepted.** Gate and execute paths share cache-key construction; stale negative lookup behavior and delimiter collision coverage were addressed. The review’s timing concern was fixed with a wider TTL window and an explicit timing-window assertion; recorded builds/tests passed at that point.
- **W5d MoE preflight (X15): implemented and reviewed, calibration unvalidated.** Placement model and CLI behavior were checked. Reported GTT errors exceed the stated 10% criterion in two of four calibration cases; an idle-GTT baseline is still needed. Do not call the estimate calibrated.
- **T1d harness (X18): done/accepted with MAJOR rejected.** The reviewer’s claim that the no-XDNA-library arm still loaded the backend was rejected after checking `unset_env` handling and the child environment. Harness unit/dry-run results are documented in the review; this is not evidence that the controlled model matrix ran.
- **M1 cohercer model modes (X20): done/PASS.** Explicit dense presets keep dense memory checks; Inkling runs MoE preflight. Review records 247 Python tests passing plus dry-run checks. Cohercer is intended to remain a small set of tuned per-model modes, with MoE preflight only for MoE modes.
- **V1c Vulkan NVFP4 scale (X17): implementation/review pass-with-fixes; P1 incomplete.** Commit `360d798d` is on the separate `llama.cpp-vkscale` branch `vk-nvfp4-scale`. Backend parity/build evidence is recorded, but real-model quality (G-K3) and real-graph Vulkan placement evidence are missing. Device-lost cause is not established.
- **W3 routing tests: edited, unbuilt/unrun.** X19 findings were addressed in `test_hax_routing.cpp` and the W3 matrix row. DeepSeek W3d edits are present, but no build, CTest, or W3 regex run has validated them. Re-run CMake before building because `tests/CMakeLists.txt` now detects `XDNA_TEST_CPU_ACCEPTS_NEG_IDS`.

## Known negative expert-ID bug

XDNA HAX can forward `-1` expert IDs to CPU fallback. The `build-v3` tree linked to `llama.cpp-inkling` skips negative IDs correctly. The stock `~/llama.cpp` CPU implementation has the relevant assert compiled out under `NDEBUG`, so the negative ID silently indexes out of bounds; it is not reliably a crash. The backend-side fix remains pending. The W3 row currently uses `{XDNA_BUILD}` (stock), intentionally exercising this known-bug branch; decide whether the runtime row should instead use `{XDNA_BUILD_V3}` while retaining a separate stock behavior check.

## Agent/work policy recorded this session

- No Claude agents. The gyan Codex subscription is out of quota until **2026-12-04 13:25**; do not use the `doomsday` Codex instance.
- For harder tasks, use DeepSeek V4.1 Flash through commandcode in file-only mode, with a Luna notesiitm agent to build/test. Reviewers must provide review files, and their claims should be cross-checked.
- Keep cohercer to a small set of tuned per-model modes; run MoE preflight only for MoE modes.

## Open items for next session

- [ ] Re-run CMake configuration before any W3 build so `XDNA_TEST_CPU_ACCEPTS_NEG_IDS` is detected; then build/test both relevant trees, run CTest, and validate W3 output regexes against actual output. Resolve whether the W3 row targets stock `{XDNA_BUILD}` or `{XDNA_BUILD_V3}`.
- [ ] Implement the pending backend fix for `-1` expert IDs reaching XDNA HAX CPU fallback.
- [ ] Run V1 device-lost A/B with op offload enabled versus `--no-op-offload`. It was blocked by the `MemAvailable < 17 GiB` gate. Free RAM first (close Firefox, previously about 2.3 GB), then recheck memory while holding the model lock.
- [ ] Complete V1 P1 evidence: G-K3 quality and real-graph Vulkan placement for scaled expert ops. Keep the device-lost explanation as a hypothesis until A/B placement/allocation evidence supports it.
- [ ] Run the actual controlled P0 W0 baseline matrix; current historical/single-run measurements do not satisfy the planned controlled baseline.
- [ ] Decide whether/when to commit and open a PR for the accumulated repository work; checkpoint `f7f6e3f` itself was the starting state for these notes.
