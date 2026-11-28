"""Tests for gate/mod_launcher.py (zero-resident-RAM on-demand reviewer)."""

from __future__ import annotations
import unittest

from common.schemas import ModVerdict, OutboundRequest
from gate.mod_launcher import (
    CPU_LLAMA_SERVER,
    FLM_NPU,
    ModLaunchError,
    OnDemandModLauncher,
    unavailable,
)
from gate.pipeline import run


def _clean_request() -> OutboundRequest:
    return OutboundRequest(
        problem_class="algorithm",
        abstract_setup="Generic sorting setup.",
        question="How to sort a list?",
        constraints=["O(n log n)"],
    )


def _noop_audit(stage, request, detail, approved):
    pass


def _cfg(runtime: str, *, timeout_sec: float = 5.0, sandbox: bool = True) -> dict:
    return {
        "brain": {
            "runtime": runtime,
            "llama_server_bin": "/opt/llama.cpp/build/bin/llama-server",
        },
        "flm": {
            "bin": "/usr/local/bin/flm",
            "base_url": "http://127.0.0.1:52625/v1",
            "mod_model": "lfm2.5-it:1.2b",
            "require_zero_egress": sandbox,
        },
        "mod": {
            "flm_url": "http://127.0.0.1:52625/v1",
            "flm_model": "lfm2.5-it:1.2b",
            "cpu_fallback_url": "http://127.0.0.1:8081/v1",
            "cpu_fallback_model": "lfm2.5-it-1.2b-cpu",
            "timeout_sec": timeout_sec,
        },
    }


class FakeHandle:
    """Stand-in for a spawned reviewer process; records lifecycle calls."""

    def __init__(self, argv, *, fail_stop: bool = False):
        self.argv = list(argv)
        self.pid = 424242
        self.alive = True
        self.stop_calls = 0
        self.kill_calls = 0
        self.fail_stop = fail_stop

    def poll(self):
        return None if self.alive else 0

    def wait(self, timeout=None):
        self.alive = False
        return 0

    def stop(self):
        self.stop_calls += 1
        if self.fail_stop:
            raise RuntimeError("synthetic stop failure")
        self.alive = False

    def kill(self):
        self.kill_calls += 1
        self.alive = False


class Factory:
    def __init__(self, *, handles=None, error=None, handle_none=False):
        self.handles = handles or []
        self.error = error
        self.handle_none = handle_none
        self.argvs: list[list[str]] = []

    def __call__(self, argv):
        self.argvs.append(list(argv))
        if self.error is not None:
            raise self.error
        if self.handle_none:
            return None
        handle = FakeHandle(argv)
        self.handles.append(handle)
        return handle


def _healthy(handle, spec):
    return True


def _reviewer(value):
    def reviewer(handle, req, *, spec, timeout_s):
        return value
    return reviewer


class BackendRoutingTests(unittest.TestCase):
    def test_llama_cpp_brain_launches_sandboxed_flm_on_npu(self):
        launcher = OnDemandModLauncher(_cfg("llama_cpp"))
        spec = launcher.build_launch_spec()
        self.assertEqual(spec.backend, FLM_NPU)
        self.assertTrue(spec.sandboxed)
        argv = launcher.build_launch_command()
        self.assertIsInstance(argv, list)
        self.assertEqual(argv[:5][0], "systemd-run")
        self.assertIn("IPAddressDeny=any", argv)
        self.assertIn("IPAddressAllow=localhost", argv)
        self.assertIn("serve", argv)
        self.assertIn("lfm2.5-it:1.2b", argv)
        self.assertEqual(spec.base_url, "http://127.0.0.1:52625/v1")
        # Exactly one process is described: no shell string is ever built.
        self.assertTrue(all(isinstance(part, str) for part in argv))

    def test_llama_cpp_brain_can_disable_sandbox(self):
        launcher = OnDemandModLauncher(_cfg("llama_cpp", sandbox=False))
        argv = launcher.build_launch_command()
        self.assertNotIn("systemd-run", argv)
        self.assertEqual(argv[0], "/usr/local/bin/flm")
        self.assertEqual(argv[1], "serve")

    def test_flm_brain_launches_cpu_llama_server_with_ngl_zero(self):
        launcher = OnDemandModLauncher(
            _cfg("flm"), reviewer_gguf="~/.local/share/admin-agent/models/reviewer.gguf"
        )
        spec = launcher.build_launch_spec()
        self.assertEqual(spec.backend, CPU_LLAMA_SERVER)
        self.assertFalse(spec.sandboxed)
        argv = launcher.build_launch_command()
        self.assertEqual(argv[0], "/opt/llama.cpp/build/bin/llama-server")
        self.assertIn("-ngl", argv)
        self.assertEqual(argv[argv.index("-ngl") + 1], "0")
        self.assertNotIn("systemd-run", argv)
        self.assertNotIn("serve", argv)
        self.assertEqual(spec.base_url, "http://127.0.0.1:8081/v1")
        self.assertIn("reviewer.gguf", " ".join(argv))

    def test_flm_brain_never_creates_second_amdxdna_context(self):
        # The CPU reviewer must never point at the FLM/NPU endpoint.
        launcher = OnDemandModLauncher(_cfg("flm"))
        spec = launcher.build_launch_spec()
        self.assertNotEqual(spec.base_url, _cfg("flm")["flm"]["base_url"])
        self.assertIn("127.0.0.1:8081", spec.base_url)

    def test_unsupported_runtime_is_rejected(self):
        with self.assertRaises(ModLaunchError):
            OnDemandModLauncher(_cfg("openvino"))

    def test_default_config_loads_hybrid_toml(self):
        launcher = OnDemandModLauncher()
        spec = launcher.build_launch_spec()
        self.assertIn(spec.backend, (FLM_NPU, CPU_LLAMA_SERVER))


class LifecycleTests(unittest.TestCase):
    def test_zero_resident_state_before_review(self):
        factory = Factory()
        launcher = OnDemandModLauncher(
            _cfg("llama_cpp"), process_factory=factory, health_check=_healthy
        )
        self.assertFalse(launcher.is_running)
        self.assertIsNone(launcher.pid)
        self.assertEqual(factory.argvs, [])

    def test_review_returns_verdict_and_returns_to_zero_state(self):
        factory = Factory()
        verdict = ModVerdict(leaky=False, suspect_spans=[], rewrite=None)
        launcher = OnDemandModLauncher(
            _cfg("llama_cpp"),
            process_factory=factory,
            health_check=_healthy,
            reviewer_fn=_reviewer(verdict),
        )
        self.assertFalse(launcher.is_running)
        result = launcher.review(_clean_request())
        self.assertIs(result, verdict)
        self.assertFalse(launcher.is_running)
        self.assertIsNone(launcher.pid)
        self.assertEqual(len(factory.handles), 1)
        self.assertGreaterEqual(factory.handles[0].stop_calls, 1)

    def test_teardown_runs_when_reviewer_raises(self):
        factory = Factory()

        def boom(handle, req, *, spec, timeout_s):
            raise RuntimeError("synthetic reviewer crash")

        launcher = OnDemandModLauncher(
            _cfg("llama_cpp"), process_factory=factory, health_check=_healthy, reviewer_fn=boom
        )
        verdict = launcher.review(_clean_request())
        self.assertTrue(verdict.leaky)
        self.assertIn("mod_unavailable", verdict.suspect_spans[0])
        self.assertFalse(launcher.is_running)
        self.assertIsNone(launcher.pid)
        self.assertGreaterEqual(factory.handles[0].stop_calls, 1)
        self.assertFalse(factory.handles[0].alive)

    def test_teardown_runs_when_health_check_raises(self):
        factory = Factory()

        def bad_health(handle, spec):
            raise RuntimeError("synthetic health failure")

        launcher = OnDemandModLauncher(
            _cfg("llama_cpp"), process_factory=factory, health_check=bad_health
        )
        verdict = launcher.review(_clean_request())
        self.assertTrue(verdict.leaky)
        self.assertFalse(launcher.is_running)
        self.assertGreaterEqual(factory.handles[0].stop_calls, 1)

    def test_stop_failure_still_kills_and_resets_state(self):
        factory = Factory()
        original = FakeHandle

        def make(argv):
            handle = original(argv, fail_stop=True)
            factory.handles.append(handle)
            return handle

        launcher = OnDemandModLauncher(
            _cfg("llama_cpp"),
            process_factory=make,
            health_check=_healthy,
            reviewer_fn=_reviewer(ModVerdict(False, [], None)),
        )
        result = launcher.review(_clean_request())
        self.assertFalse(result.leaky)
        self.assertFalse(launcher.is_running)
        self.assertIsNone(launcher.pid)
        self.assertGreaterEqual(factory.handles[0].kill_calls, 1)


class FailClosedTests(unittest.TestCase):
    def test_launch_error_is_leaky(self):
        factory = Factory(error=OSError("synthetic spawn failure"))
        launcher = OnDemandModLauncher(
            _cfg("llama_cpp"), process_factory=factory, health_check=_healthy
        )
        verdict = launcher.review(_clean_request())
        self.assertTrue(verdict.leaky)
        self.assertIn("mod_unavailable", verdict.suspect_spans[0])
        self.assertIn("launch failed", verdict.reason)
        self.assertFalse(launcher.is_running)

    def test_missing_handle_is_leaky(self):
        factory = Factory(handle_none=True)
        launcher = OnDemandModLauncher(
            _cfg("llama_cpp"), process_factory=factory, health_check=_healthy
        )
        verdict = launcher.review(_clean_request())
        self.assertTrue(verdict.leaky)
        self.assertIn("no process handle", verdict.reason)

    def test_unhealthy_process_is_leaky_and_stopped(self):
        factory = Factory()
        launcher = OnDemandModLauncher(
            _cfg("llama_cpp"),
            process_factory=factory,
            health_check=lambda handle, spec: False,
        )
        verdict = launcher.review(_clean_request())
        self.assertTrue(verdict.leaky)
        self.assertIn("health check failed", verdict.reason)
        self.assertFalse(launcher.is_running)
        self.assertGreaterEqual(factory.handles[0].stop_calls, 1)

    def test_reviewer_timeout_exception_is_leaky(self):
        factory = Factory()

        def slow(handle, req, *, spec, timeout_s):
            raise TimeoutError("synthetic timeout")

        launcher = OnDemandModLauncher(
            _cfg("llama_cpp"), process_factory=factory, health_check=_healthy, reviewer_fn=slow
        )
        verdict = launcher.review(_clean_request())
        self.assertTrue(verdict.leaky)
        self.assertIn("timeout", verdict.reason)

    def test_wall_clock_timeout_is_leaky(self):
        factory = Factory()
        ticks = iter([100.0, 105.0])

        launcher = OnDemandModLauncher(
            _cfg("llama_cpp", timeout_sec=3.0),
            process_factory=factory,
            health_check=_healthy,
            reviewer_fn=_reviewer(ModVerdict(False, [], None)),
            clock=lambda: next(ticks),
        )
        verdict = launcher.review(_clean_request())
        self.assertTrue(verdict.leaky)
        self.assertIn("timeout", verdict.reason)
        self.assertFalse(launcher.is_running)

    def test_malformed_dict_verdict_is_leaky(self):
        launcher = OnDemandModLauncher(
            _cfg("llama_cpp"),
            process_factory=Factory(),
            health_check=_healthy,
            reviewer_fn=_reviewer({"not": "a verdict"}),
        )
        verdict = launcher.review(_clean_request())
        self.assertTrue(verdict.leaky)
        self.assertIn("malformed verdict", verdict.reason)

    def test_non_verdict_return_is_leaky(self):
        launcher = OnDemandModLauncher(
            _cfg("llama_cpp"),
            process_factory=Factory(),
            health_check=_healthy,
            reviewer_fn=_reviewer("not json"),
        )
        verdict = launcher.review(_clean_request())
        self.assertTrue(verdict.leaky)

    def test_invalid_rewrite_type_is_leaky(self):
        bad = ModVerdict(leaky=False, suspect_spans=[], rewrite="not a request")
        launcher = OnDemandModLauncher(
            _cfg("llama_cpp"),
            process_factory=Factory(),
            health_check=_healthy,
            reviewer_fn=_reviewer(bad),
        )
        self.assertTrue(launcher.review(_clean_request()).leaky)

    def test_valid_dict_verdict_is_accepted(self):
        launcher = OnDemandModLauncher(
            _cfg("llama_cpp"),
            process_factory=Factory(),
            health_check=_healthy,
            reviewer_fn=_reviewer(
                {"leaky": False, "suspect_spans": [], "rewrite": None}
            ),
        )
        verdict = launcher.review(_clean_request())
        self.assertFalse(verdict.leaky)
        self.assertIsInstance(verdict, ModVerdict)

    def test_invalid_request_object_is_leaky(self):
        launcher = OnDemandModLauncher(_cfg("llama_cpp"), process_factory=Factory())
        verdict = launcher.review({"not": "a request"})
        self.assertTrue(verdict.leaky)

    def test_unavailable_helper_is_fail_closed(self):
        verdict = unavailable("boom")
        self.assertTrue(verdict.leaky)
        self.assertEqual(verdict.suspect_spans, ["mod_unavailable: boom"])
        self.assertIsNone(verdict.rewrite)


class PipelineIntegrationTests(unittest.TestCase):
    def _launcher(self, factory, verdict):
        return OnDemandModLauncher(
            _cfg("llama_cpp"),
            process_factory=factory,
            health_check=_healthy,
            reviewer_fn=_reviewer(verdict),
        )

    def test_clean_request_reaches_cloud_and_reviewer_is_stopped(self):
        factory = Factory()
        launcher = self._launcher(factory, ModVerdict(False, [], None))
        calls: list[str] = []

        def cloud(approved):
            calls.append("cloud")
            return {"raw": "ok"}

        result = run(
            _clean_request(),
            mod=launcher,
            approve=lambda _r: True,
            cloud=cloud,
            denylist=[],
            audit=_noop_audit,
        )
        self.assertEqual(result.status, "sent")
        self.assertEqual(calls, ["cloud"])
        self.assertFalse(launcher.is_running)
        self.assertGreaterEqual(factory.handles[0].stop_calls, 1)

    def test_leaky_launcher_blocks_cloud(self):
        factory = Factory()
        launcher = self._launcher(
            factory, ModVerdict(leaky=True, suspect_spans=["synthetic leak"], rewrite=None)
        )
        calls: list[str] = []

        def cloud(approved):
            calls.append("cloud")
            return {"raw": "ok"}

        result = run(
            _clean_request(),
            mod=launcher,
            approve=lambda _r: True,
            cloud=cloud,
            denylist=[],
            audit=_noop_audit,
        )
        self.assertEqual(result.status, "blocked")
        self.assertEqual(calls, [])
        self.assertFalse(launcher.is_running)

    def test_unavailable_launcher_blocks_cloud_before_any_call(self):
        factory = Factory(error=OSError("synthetic spawn failure"))
        launcher = OnDemandModLauncher(
            _cfg("llama_cpp"), process_factory=factory, health_check=_healthy
        )
        calls: list[str] = []

        def cloud(approved):
            calls.append("cloud")
            return {"raw": "ok"}

        result = run(
            _clean_request(),
            mod=launcher,
            approve=lambda _r: True,
            cloud=cloud,
            denylist=[],
            audit=_noop_audit,
        )
        self.assertEqual(result.status, "blocked")
        self.assertEqual(calls, [])
        self.assertFalse(launcher.is_running)

    def test_launcher_is_callable_directly(self):
        launcher = self._launcher(Factory(), ModVerdict(False, [], None))
        verdict = launcher(_clean_request())
        self.assertFalse(verdict.leaky)
        self.assertFalse(launcher.is_running)


if __name__ == "__main__":
    unittest.main()
