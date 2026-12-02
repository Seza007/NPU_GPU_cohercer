# V2 co-execution session notes — 2026-12-02

## Inkling Unbound v3.1

The Unbound v3.1 Q4_K_M file from nokeepai (17.78 GB) replaced the earlier UD model. Its expert tensors use Q4_K_M gate/up and Q8_0 or Q5_0 down projections. The recorded `llama-bench` attempts did not produce benchmark rows. With XDNA loaded and `-ncmoe 18`, the process was globally OOM-killed. With XDNA disabled and `--no-host 1`, the watchdog stopped the run at 0.56 GiB available memory. Current preflight reports no fitting configuration at the available RAM. A smaller quantization, such as v3.1 IQ3_M (13.26 GB), remains an open decision for the user. `cohercer serve --preset inkling` warns when preflight does not fit but proceeds to launch; that can OOM the desktop.

## Original v2 plan review

Y1 (Opus) reviewed the original parallel plan. It found micro-batch pipelining impossible without llama.cpp changes, judged the host-import path likely dead, and estimated roughly 1.05–1.15× improvement for Qwen prefill only. It identified no expected gain for Inkling.

## R2 work packages and reviews

The following implementation packages appear in the session commits and have review records:

- WP-00 scaffolding and WP-01 co-execution contracts: committed; included with the Y1 plan review, which gave the original proposal a rethink direction.
- WP-02 sibling matcher and WP-20 buffer-free hook: committed. Y3 initially returned FAIL on callback lifetime safety; the recorded resolution added synchronization and tests. WP-02 matcher mutation checks were not independently reviewed.
- WP-03 split table/planner and WP-06 configuration: committed. Y6 recorded its implementation and verification; Y7 returned PASS with no blocking defects.
- WP-04 wave executor/fake engine: committed. Y2 returned PASS-WITH-FIXES; the fixes and API v2/v3 checks are documented in that review.
- WP-05 CPU co-engine: committed. Y4 documented TSAN follow-up but did not deliver the requested full adversarial review; its report does not give a pass verdict.
- WP-07 budget/Amdahl model and WP-08 split-table generator: committed. Y5 returned PASS-WITH-FIXES.

WP-21 graph-compute integration is in progress. WP-10 host-import probe and WP-11 Vulkan co-engine are GPU work and remain. WP-22 cohercer integration is blocked. Tier D remains blocked by its prerequisites: the Qwen SSD and bundle for hardware/model work, and the user's quantization decision for Inkling. The plan gates enabling co-execution by default on a measured/modelled 1.05× speedup threshold.

## Agent and quota notes

The session record says a dying agent truncated `scripts/cohercer.py` mid-task on 2026-11-29; it was restored from HEAD. It also records unfinished agent work, including a CPU co-engine review draft that was not completed. The operational note names OpenCode's free quota and a CommandCode weekly quota ending 2026-12-02 16:56 UTC. These are recorded as session constraints, not as implementation results.
