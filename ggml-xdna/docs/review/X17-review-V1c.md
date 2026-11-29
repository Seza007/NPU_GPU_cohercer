# X17 review — V1c NVFP4 Vulkan scale

Reviewed `d83f1d7e` against parent `556ea86` and P1 in `docs/inkling2_npu_plan_v2.md`. Read-only review; no tests or model loads were run.

## Findings

### MAJOR — P1 acceptance evidence is incomplete

**File:** `tests/test-backend-ops.cpp:13760-13787`

The new cases cover Inkling shapes at n=1, 8, and 512 and small negative-ID cases at n=1, 8, and 16. They do not cover the P1 acceptance set n=1/8/9/32 for the real 128-expert shapes, and the focused negative-ID cases do not exercise K=1152/2304. The commit's report of parity for its added cases is useful but does not establish the stated P1 coverage boundary. The plan also requires a quality harness/artifact (G-K3) and graph evidence that the scaled expert op actually executes on Vulkan; the evidence note says these remain pending. A CPU fallback could therefore pass parity without validating the intended offload.

**Failure scenario:** a token-count-dependent indexing/dispatch issue at n=9 or n=32, or scheduler fallback to CPU on the real graph, remains undetected while the work is treated as P1 complete.

**Suggested fix:** add the plan's n=9/32 parity cases at K=1152 and K=2304, then record the G-K3 quality result and backend graph placement/counter evidence before marking P1 accepted. Keep the status explicitly in-progress until those gates pass.

## Reviewed claims and scope

- Weight scales are obtained from `ggml_get_src_scale(op, 0)` and the `supports_op` path rejects unsupported src[4] scale inputs at `ggml-vulkan.cpp:16862-16864`. For MUL_MAT_ID the accepted shapes are constrained to scalar `[1]`, vector `[n_as]`, or `[n_out,n_as]` with singleton trailing dimensions (`16947-16955`). That matches the documented per-tensor, per-expert, and per-channel-per-expert layouts.
- The added entry-point assertions (`8328`, `9028`) protect against accidental fused dispatch with a scaled input; `ggml_vk_can_fuse` independently rejects weight-scaled roots (`14980`). The scale is applied after the unfused matmul when it was not folded (`9035-9036`). The fusion assertion also covers the MUL_MAT_ID_MUL decode path because the root remains a scaled MUL_MAT_ID. No scale-dropping route was identified in the reviewed dispatch paths.
- The commit's tests include view/offset and negative-id exercise inherited from/combined with the test fixtures described in `VULKAN_SCALE.md`; the expert-index expression and shape restrictions are consistent with the `[n_expert_used,n_tokens]` ids convention described there. The evidence note records the indexing review and offset handling. I did not independently execute the tests.
- The reported real-model `ErrorDeviceLost` does not establish the proposed cause (CPU-resident experts copied to GTT). That is plausible but remains a hypothesis: no placement trace was captured before the failure. Confirm it by rerunning the same model, prompt, backend, and memory state with op offload enabled and disabled (`--no-op-offload`), collecting scheduler placement logs, Vulkan allocation/GTT telemetry, and the point of failure. The hypothesis is supported if the failing run shows CPU-resident expert tensors being copied/allocated on Vulkan immediately before device loss, while the no-op-offload control avoids that copy and loads successfully; a failure without such copies, or the same failure in the control, points elsewhere. Do not claim it as root cause until this A/B evidence exists.

## Verdict

**PASS-WITH-FIXES** — the commit's fusion guard and claimed scale-shape constraints appear sound on inspection, but P1 acceptance needs the missing coverage and real-graph/quality evidence above.
