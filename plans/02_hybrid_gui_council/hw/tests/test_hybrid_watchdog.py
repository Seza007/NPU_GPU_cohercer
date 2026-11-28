from dataclasses import FrozenInstanceError
import unittest

from hw.hybrid_watchdog import (
    UPSTREAM_WATCHLIST,
    HybridSessionWatchdog,
    SessionHealthSnapshot,
    parse_kernel_faults,
    parse_meminfo_available_gib,
    recommend_fallback_playbook,
)


class KernelFaultParserTests(unittest.TestCase):
    def test_clean_dmesg_returns_zero_faults(self):
        journal = "\n".join([
            "Nov 25 22:00:01 host kernel: amdgpu 0000:c4:00.0: amdgpu: SMU is initialized successfully!",
            "Nov 25 22:00:01 host kernel: amdgpu 0000:c4:00.0: amdgpu: ring gfx_0.0.0 uses VM inv eng 0",
            "Nov 25 22:00:02 host kernel: amdxdna 0000:c5:00.1: amdxdna: firmware version 1.1.2.64 loaded",
            "Nov 25 22:00:03 host kernel: amdxdna 0000:c5:00.1: initialized with 0 errors",
            "Nov 25 22:00:04 host kernel: amdgpu: ring test passed without timeouts",
        ])
        result = parse_kernel_faults(journal)
        self.assertEqual(result, {
            "amdgpu_resets": 0,
            "amdxdna_tdrs": 0,
            "map_locked_ooms": 0,
            "total_faults": 0,
            "lines": [],
        })

    def test_amdgpu_ring_timeout_reset_and_page_fault(self):
        journal = "\n".join([
            "Nov 25 22:10:01 host kernel: [drm:amdgpu_job_timedout [amdgpu]] *ERROR* ring gfx_0.0.0 timeout",
            "Nov 25 22:10:02 host kernel: amdgpu 0000:c4:00.0: amdgpu: GPU reset begin!",
            "Nov 25 22:10:05 host kernel: amdgpu 0000:c4:00.0: amdgpu: [gfxhub] page fault (src_id:0 ring:157)",
        ])
        result = parse_kernel_faults(journal)
        self.assertEqual(result["amdgpu_resets"], 3)
        self.assertEqual(result["amdxdna_tdrs"], 0)
        self.assertEqual(result["map_locked_ooms"], 0)
        self.assertEqual(result["total_faults"], 3)
        self.assertEqual(len(result["lines"]), 3)

    def test_amdxdna_tdr_and_hang(self):
        journal = "\n".join([
            "Nov 25 22:15:01 host kernel: amdxdna 0000:c5:00.1: [drm] *ERROR* TDR timeout on hwctx 2",
            "Nov 25 22:15:03 host kernel: amdxdna 0000:c5:00.1: hardware hang detected, issuing reset",
        ])
        result = parse_kernel_faults(journal)
        self.assertEqual(result["amdgpu_resets"], 0)
        self.assertEqual(result["amdxdna_tdrs"], 2)
        self.assertEqual(result["map_locked_ooms"], 0)
        self.assertEqual(result["total_faults"], 2)
        self.assertEqual(len(result["lines"]), 2)

    def test_flm_709_map_locked_err_minus_12_not_double_counted(self):
        journal = "\n".join([
            "Nov 25 22:20:01 host kernel: amdxdna 0000:c5:00.1: MAP_LOCKED pin failed err=-12",
            "Nov 25 22:20:02 host flm[4120]: mmap(MAP_LOCKED) failed: err=-12",
        ])
        result = parse_kernel_faults(journal)
        self.assertEqual(result["amdgpu_resets"], 0)
        self.assertEqual(result["amdxdna_tdrs"], 0)
        self.assertEqual(result["map_locked_ooms"], 2)
        self.assertEqual(result["total_faults"], 2)
        self.assertEqual(len(result["lines"]), 2)

    def test_mixed_fault_types_sum_correctly(self):
        journal = "\n".join([
            "kernel: amdgpu: ring sdma0 timeout",
            "kernel: amdxdna: mailbox command timed out",
            "kernel: amdxdna: bo alloc err=-12",
            "kernel: amdgpu: normal power state transition",
        ])
        result = parse_kernel_faults(journal)
        self.assertEqual(result["amdgpu_resets"], 1)
        self.assertEqual(result["amdxdna_tdrs"], 1)
        self.assertEqual(result["map_locked_ooms"], 1)
        self.assertEqual(result["total_faults"], 3)
        self.assertEqual(len(result["lines"]), 3)


class MeminfoParserTests(unittest.TestCase):
    def test_parses_memavailable_kib_to_gib(self):
        meminfo = "\n".join([
            "MemTotal:       23862436 kB",
            "MemFree:         4120000 kB",
            "MemAvailable:    2097152 kB",
            "Buffers:          120000 kB",
        ])
        self.assertAlmostEqual(parse_meminfo_available_gib(meminfo), 2.0, places=6)

    def test_parses_kib_case_and_whitespace(self):
        meminfo = "MemAvailable:\t  1048576 KiB\n"
        self.assertAlmostEqual(parse_meminfo_available_gib(meminfo), 1.0, places=6)

    def test_missing_memavailable_raises_value_error(self):
        with self.assertRaises(ValueError):
            parse_meminfo_available_gib("MemTotal: 23862436 kB\nMemFree: 100 kB\n")


class HybridSessionWatchdogTests(unittest.TestCase):
    def setUp(self):
        self.watchdog = HybridSessionWatchdog()

    def test_snapshot_is_frozen_with_zero_fault_defaults(self):
        snap = SessionHealthSnapshot(
            temp_c=75.0,
            mem_available_gib=6.0,
            major_faults_per_s=0.0,
            swap_mib=0.0,
        )
        self.assertEqual(snap.amdgpu_resets, 0)
        self.assertEqual(snap.amdxdna_tdrs, 0)
        self.assertEqual(snap.map_locked_ooms, 0)
        with self.assertRaises(FrozenInstanceError):
            snap.temp_c = 80.0  # type: ignore[misc]

    def test_default_thresholds_align_with_plan(self):
        self.assertEqual(self.watchdog.warn_temp_c, 88.0)
        self.assertEqual(self.watchdog.abort_temp_c, 95.0)
        self.assertEqual(self.watchdog.min_mem_available_gib, 2.0)
        self.assertEqual(self.watchdog.max_major_faults_per_s, 1.0)
        self.assertEqual(self.watchdog.max_swap_mib, 512.0)

    def test_ok_at_safe_boundaries(self):
        snap = SessionHealthSnapshot(
            temp_c=87.9,
            mem_available_gib=2.0,
            major_faults_per_s=0.99,
            swap_mib=512.0,
        )
        res = self.watchdog.evaluate(snap)
        self.assertEqual(res["status"], "OK")
        self.assertFalse(res["should_abort"])
        self.assertEqual(res["reasons"], [])

    def test_warn_boundaries(self):
        cases = [
            SessionHealthSnapshot(temp_c=88.0, mem_available_gib=4.0, major_faults_per_s=0.0, swap_mib=0.0),
            SessionHealthSnapshot(temp_c=94.9, mem_available_gib=4.0, major_faults_per_s=0.0, swap_mib=0.0),
            SessionHealthSnapshot(temp_c=75.0, mem_available_gib=1.99, major_faults_per_s=0.0, swap_mib=0.0),
            SessionHealthSnapshot(temp_c=75.0, mem_available_gib=1.0, major_faults_per_s=0.0, swap_mib=0.0),
            SessionHealthSnapshot(temp_c=75.0, mem_available_gib=4.0, major_faults_per_s=1.0, swap_mib=0.0),
            SessionHealthSnapshot(temp_c=75.0, mem_available_gib=4.0, major_faults_per_s=0.0, swap_mib=512.1),
        ]
        for snap in cases:
            with self.subTest(snap=snap):
                res = self.watchdog.evaluate(snap)
                self.assertEqual(res["status"], "WARN")
                self.assertFalse(res["should_abort"])
                self.assertGreaterEqual(len(res["reasons"]), 1)

    def test_abort_boundaries(self):
        cases = [
            SessionHealthSnapshot(temp_c=95.0, mem_available_gib=4.0, major_faults_per_s=0.0, swap_mib=0.0),
            SessionHealthSnapshot(temp_c=75.0, mem_available_gib=0.99, major_faults_per_s=0.0, swap_mib=0.0),
            SessionHealthSnapshot(temp_c=75.0, mem_available_gib=4.0, major_faults_per_s=0.0, swap_mib=0.0, amdgpu_resets=1),
            SessionHealthSnapshot(temp_c=75.0, mem_available_gib=4.0, major_faults_per_s=0.0, swap_mib=0.0, amdxdna_tdrs=1),
            SessionHealthSnapshot(temp_c=75.0, mem_available_gib=4.0, major_faults_per_s=0.0, swap_mib=0.0, map_locked_ooms=1),
        ]
        for snap in cases:
            with self.subTest(snap=snap):
                res = self.watchdog.evaluate(snap)
                self.assertEqual(res["status"], "ABORT")
                self.assertTrue(res["should_abort"])
                self.assertGreaterEqual(len(res["reasons"]), 1)

    def test_abort_plus_warn_collects_distinct_reasons(self):
        snap = SessionHealthSnapshot(
            temp_c=96.0,
            mem_available_gib=0.5,
            major_faults_per_s=2.5,
            swap_mib=700.0,
            amdgpu_resets=1,
        )
        res = self.watchdog.evaluate(snap)
        self.assertEqual(res["status"], "ABORT")
        self.assertTrue(res["should_abort"])
        self.assertEqual(len(res["reasons"]), 5)


class PlaybookAdvisorTests(unittest.TestCase):
    def _base_kwargs(self):
        return {
            "p50_step_s": 5.0,
            "p95_step_s": 9.0,
            "vit_share_pct": 30.0,
            "decode_tok_s": 14.0,
            "peak_pss_gib": 15.0,
            "mem_available_gib": 4.0,
            "temp_peak_c": 82.0,
            "total_faults": 0,
            "slice_max_gib": 17.5,
        }

    def test_within_g5_envelope_returns_none(self):
        kw = self._base_kwargs()
        kw.update(p50_step_s=8.0, p95_step_s=12.0, peak_pss_gib=17.5, mem_available_gib=2.0, temp_peak_c=88.0)
        rec = recommend_fallback_playbook(**kw)
        self.assertEqual(rec["playbook"], "NONE")

    def test_faults_or_critical_temp_trigger_abort(self):
        kw_fault = self._base_kwargs()
        kw_fault.update(total_faults=1, peak_pss_gib=20.0, p50_step_s=20.0)
        self.assertEqual(recommend_fallback_playbook(**kw_fault)["playbook"], "ABORT_THERMAL_OR_TDR")

        kw_temp = self._base_kwargs()
        kw_temp.update(temp_peak_c=95.0, mem_available_gib=1.0)
        self.assertEqual(recommend_fallback_playbook(**kw_temp)["playbook"], "ABORT_THERMAL_OR_TDR")

    def test_memory_pressure_triggers_playbook_f3(self):
        kw_pss = self._base_kwargs()
        kw_pss.update(peak_pss_gib=17.6, p50_step_s=15.0)
        rec_pss = recommend_fallback_playbook(**kw_pss)
        self.assertEqual(rec_pss["playbook"], "PLAYBOOK_F3_CPU_MOE_OFFLOAD")
        self.assertIn("-ot exps=CPU", rec_pss["action"])
        self.assertIn("--mlock", rec_pss["action"])

        kw_mem = self._base_kwargs()
        kw_mem.update(mem_available_gib=1.99)
        self.assertEqual(recommend_fallback_playbook(**kw_mem)["playbook"], "PLAYBOOK_F3_CPU_MOE_OFFLOAD")

        kw_custom_slice = self._base_kwargs()
        kw_custom_slice.update(peak_pss_gib=16.2, slice_max_gib=16.0)
        self.assertEqual(recommend_fallback_playbook(**kw_custom_slice)["playbook"], "PLAYBOOK_F3_CPU_MOE_OFFLOAD")

    def test_latency_with_high_vit_share_triggers_playbook_f1(self):
        kw = self._base_kwargs()
        kw.update(p50_step_s=8.1, vit_share_pct=40.0, decode_tok_s=8.0)
        rec = recommend_fallback_playbook(**kw)
        self.assertEqual(rec["playbook"], "PLAYBOOK_F1_720P_ROI")
        self.assertIn("720p", rec["action"])
        self.assertIn("480x480", rec["action"])

    def test_latency_with_low_decode_and_low_vit_triggers_playbook_f2(self):
        kw = self._base_kwargs()
        kw.update(p95_step_s=12.1, vit_share_pct=39.9, decode_tok_s=9.9)
        rec = recommend_fallback_playbook(**kw)
        self.assertEqual(rec["playbook"], "PLAYBOOK_F2_SMALLER_VLM")
        self.assertIn("UD-IQ3_XXS", rec["action"])
        self.assertIn("qwen3.5:9b", rec["action"])

    def test_latency_with_adequate_decode_and_low_vit_defaults_to_playbook_f1(self):
        kw = self._base_kwargs()
        kw.update(p50_step_s=9.2, vit_share_pct=25.0, decode_tok_s=10.0)
        rec = recommend_fallback_playbook(**kw)
        self.assertEqual(rec["playbook"], "PLAYBOOK_F1_720P_ROI")


class UpstreamWatchlistTests(unittest.TestCase):
    def test_watchlist_contains_expected_passive_entries(self):
        self.assertIsInstance(UPSTREAM_WATCHLIST, tuple)
        refs = {item.ref for item in UPSTREAM_WATCHLIST}
        self.assertEqual(refs, {
            "ggml-org/llama.cpp#32740",
            "ggml-org/llama.cpp#32218",
            "ggml-org/llama.cpp#21725",
        })
        for item in UPSTREAM_WATCHLIST:
            self.assertEqual(item.status, "watching")
            self.assertIsInstance(item.trigger_condition, str)
            self.assertTrue(item.trigger_condition.strip())
            with self.assertRaises(FrozenInstanceError):
                item.status = "merged"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
