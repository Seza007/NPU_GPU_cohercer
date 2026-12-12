# MASKPOLL validation recheck

**Reviewed commits:** `f5ee5e2`, `fb74844`, `c7fe8df`  
**Verdict: merge.** The prior P2 and P3 findings are addressed, the cache scan found no bundle incompatibility with the new allow-list, and the v1.0 validator/tests show no regression.

## Findings

### [P2] Resolved — constrain v0.1 MASKPOLL targets and conditions

`ValidatorV01::parse_op` now accepts MASKPOLL only for row-0 ShimDMA channel status registers from `0x1D220` through `0x1D22C` at four-byte alignment, and rejects values containing bits outside the mask. The positive fixture polls MM2S_0 status at `0x1D228` with mask `0x00400000` and value zero, matching the cited real bundle poll. Negative fixtures cover a BD register, task queue, non-shim row, out-of-window register, and impossible condition.

### [P3] Resolved — positive NOOP case

The positive v0.1 fixture appends a NOOP and validates the stream. The unsupported-opcode test now uses opcode 2, so it continues testing rejection independently of NOOP support.

### [P2] No incompatibility found — cached bundle scan

Scanned every `*.insts.bin` under `~/.cache/ggml-xdna` with a small Python parser following the specified v0.1 packet layouts. All 38 files had header `0x06040100`; all 38 parsed through their declared op counts without framing errors. No MASKPOLL target fell outside row 0 and the aligned `0x1D220..0x1D22C` register window. Thus, no currently cached bundle loaded by the backend is rejected by the new address allow-list.

### [P2] No v1.0 regression found

The implementation diff confines the new address/condition checks and NOOP case to `ValidatorV01`; the v1.0 parser is unchanged. `test_seq_validator` passed with **34,755 checks and 0 failures**, including v1.0 coverage and the v0.1 positive/negative cases.
