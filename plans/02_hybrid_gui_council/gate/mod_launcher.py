"""Zero-resident-RAM on-demand privacy reviewer launcher.

The gate's local judge is never resident while the GUI loop runs. A review
starts a short-lived reviewer process, sends it exactly one scrubbed request,
and tears the process down again in a ``finally`` block so resident memory
returns to zero immediately.

Backend selection follows plan.md Phase 3 (Step 3.1):

* ``brain.runtime == "llama_cpp"`` -> the FLM NPU reviewer
  (``lfm2.5-it:1.2b``) inside the zero-egress sandbox. FLM is not the brain,
  so the NPU is free.
* ``brain.runtime == "flm"`` -> a CPU ``llama-server`` with ``-ngl 0``. A
  second ``amdxdna`` context must never be created alongside ``flm serve``
  (column contention / TDRs).

Every failure path is fail-closed: launch errors, health-check failures,
timeouts, reviewer exceptions, and malformed verdicts all return a leaky
verdict so ``gate.pipeline.run`` can never send.

Process spawning, health checks, the reviewer call, and the clock are all
injectable, so no test ever starts a real server or opens a socket.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import threading
import time
import urllib.parse
import urllib.request

from common.hybrid_config import load_hybrid
from common.schemas import MOD_VERDICT_JSON_SCHEMA, ModVerdict, OutboundRequest

from .mod import _default_post as _mod_post

# A 1-2B GGUF for the CPU reviewer path. Overridable via [mod].cpu_fallback_gguf
# or the ``reviewer_gguf`` constructor argument.
DEFAULT_CPU_REVIEWER_GGUF = "~/.local/share/admin-agent/models/lfm2.5-it-1.2b.gguf"
DEFAULT_FLM_REVIEWER_MODEL = "lfm2.5-it:1.2b"
DEFAULT_CPU_REVIEWER_CTX = 4096
DEFAULT_HEALTH_TIMEOUT = 10.0

FLM_NPU = "flm_npu"
CPU_LLAMA_SERVER = "cpu_llama_server"
_RUNTIME_BACKENDS = {"llama_cpp": FLM_NPU, "flm": CPU_LLAMA_SERVER}

_SANDBOX_ARGS = (
    "systemd-run",
    "--user",
    "--scope",
    "--quiet",
    "--collect",
    "-p",
    "IPAddressDeny=any",
    "-p",
    "IPAddressAllow=localhost",
)

_REVIEWER_SYSTEM_PROMPT = (
    "You are a privacy gate. Examine the outbound request below. "
    "Return a JSON object with exactly three fields: "
    '"leaky" (boolean), "suspect_spans" (list of strings), and '
    '"rewrite" (a cleaned OutboundRequest or null). '
    "If the request contains project-specific names, paths, IPs, emails, "
    "hostnames, part numbers, secrets, or identifiers, set leaky=true. "
    "If you can rewrite the request to remove the leak while keeping the "
    "technical question intact, put the rewrite in the rewrite field. "
    "Return only the JSON object, no commentary."
)


class ModLaunchError(RuntimeError):
    """Raised when the reviewer backend cannot be selected or launched."""


@dataclass
class UnavailableVerdict(ModVerdict):
    """Fail-closed verdict that also carries the machine-readable reason.

    ``reason`` is additive metadata; ``gate.pipeline`` only reads the three
    schema fields, so this remains a valid :class:`ModVerdict`.
    """

    reason: str = ""


@dataclass(frozen=True)
class LaunchSpec:
    """Pure description of the transient reviewer process."""

    backend: str
    argv: tuple[str, ...]
    base_url: str
    model: str
    sandboxed: bool


def _host_port(url: str) -> tuple[str, int]:
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return host, port


def _expand(token: str) -> str:
    return str(Path(token).expanduser())


def when_brain_is_llama_cpp(cfg: dict, *, sandbox: bool = True) -> LaunchSpec:
    """FLM NPU reviewer: safe because ``llama.cpp`` (not FLM) owns the brain."""
    flm = cfg["flm"]
    mod_cfg = cfg["mod"]
    model = mod_cfg.get("flm_model") or flm.get("mod_model") or DEFAULT_FLM_REVIEWER_MODEL
    base_url = mod_cfg.get("flm_url") or flm["base_url"]
    host, port = _host_port(base_url)
    argv: list[str] = []
    if sandbox:
        argv.extend(_SANDBOX_ARGS)
    argv.extend([_expand(flm["bin"]), "serve", model, "--host", host, "--port", str(port)])
    return LaunchSpec(
        backend=FLM_NPU,
        argv=tuple(argv),
        base_url=base_url,
        model=model,
        sandboxed=sandbox,
    )


def when_brain_is_flm(
    cfg: dict,
    *,
    reviewer_gguf: str | None = None,
) -> LaunchSpec:
    """CPU ``llama-server`` reviewer: never a second ``amdxdna`` context."""
    brain = cfg["brain"]
    mod_cfg = cfg["mod"]
    gguf = reviewer_gguf or mod_cfg.get("cpu_fallback_gguf") or DEFAULT_CPU_REVIEWER_GGUF
    base_url = mod_cfg.get("cpu_fallback_url") or "http://127.0.0.1:8081/v1"
    model = mod_cfg.get("cpu_fallback_model") or "lfm2.5-it-1.2b-cpu"
    ctx = int(mod_cfg.get("reviewer_ctx", DEFAULT_CPU_REVIEWER_CTX))
    host, port = _host_port(base_url)
    argv = [
        _expand(brain.get("llama_server_bin") or "llama-server"),
        "--model",
        _expand(gguf),
        "-ngl",
        "0",
        "--host",
        host,
        "--port",
        str(port),
        "-c",
        str(ctx),
    ]
    return LaunchSpec(
        backend=CPU_LLAMA_SERVER,
        argv=tuple(argv),
        base_url=base_url,
        model=model,
        sandboxed=False,
    )


def _valid_verdict(verdict) -> bool:
    return (
        isinstance(verdict, ModVerdict)
        and isinstance(verdict.leaky, bool)
        and isinstance(verdict.suspect_spans, list)
        and all(isinstance(span, str) for span in verdict.suspect_spans)
        and (verdict.rewrite is None or isinstance(verdict.rewrite, OutboundRequest))
    )


def _coerce_verdict(value) -> ModVerdict | None:
    if not isinstance(value, ModVerdict) and not isinstance(value, dict):
        return None
    try:
        verdict = value if isinstance(value, ModVerdict) else ModVerdict.from_dict(value)
    except Exception:
        return None
    return verdict if _valid_verdict(verdict) else None


def unavailable(reason: str) -> UnavailableVerdict:
    """Build the fail-closed verdict used for every reviewer failure."""
    return UnavailableVerdict(
        leaky=True,
        suspect_spans=[f"mod_unavailable: {reason}"],
        rewrite=None,
        reason=reason,
    )


class _SubprocessHandle:
    """Minimal handle over a real child process (never used in tests)."""

    def __init__(self, argv: list[str]):
        self.argv = argv
        self.pid = None
        self._proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            shell=False,
        )
        self.pid = self._proc.pid

    def poll(self):
        return self._proc.poll()

    def wait(self, timeout=None):
        return self._proc.wait(timeout=timeout)

    def stop(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()

    def kill(self) -> None:
        self._proc.kill()


class OnDemandModLauncher:
    """Start a short-lived reviewer per request and always tear it down.

    Instances are callable, so they can be passed directly as ``mod=`` to
    :func:`gate.pipeline.run`.
    """

    def __init__(
        self,
        cfg: dict | None = None,
        *,
        process_factory=None,
        health_check=None,
        reviewer_fn=None,
        clock=None,
        reviewer_gguf: str | None = None,
        sandbox: bool | None = None,
    ):
        self.cfg = cfg if cfg is not None else load_hybrid()
        runtime = self.cfg.get("brain", {}).get("runtime")
        if runtime not in _RUNTIME_BACKENDS:
            raise ModLaunchError(
                f"unsupported brain.runtime {runtime!r}; expected one of "
                f"{tuple(_RUNTIME_BACKENDS)}"
            )
        self.runtime = runtime
        if sandbox is None:
            sandbox = bool(self.cfg.get("flm", {}).get("require_zero_egress", True))
        self.sandbox = sandbox
        self.reviewer_gguf = reviewer_gguf

        self._process_factory = process_factory or _SubprocessHandle
        self._health_check = health_check or self._default_health_check
        self._reviewer_fn = reviewer_fn or self._default_reviewer
        self._clock = clock or time.monotonic

        self._lock = threading.Lock()
        self._handle = None
        self._running = False

    # ------------------------------------------------------------------
    # Pure launch planning
    # ------------------------------------------------------------------

    def build_launch_spec(self) -> LaunchSpec:
        """Return the exact reviewer process description for this runtime."""
        if self.runtime == "llama_cpp":
            return when_brain_is_llama_cpp(self.cfg, sandbox=self.sandbox)
        return when_brain_is_flm(self.cfg, reviewer_gguf=self.reviewer_gguf)

    def build_launch_command(self) -> list[str]:
        """Return the argv list that starts the reviewer (no ``shell=True``)."""
        return list(self.build_launch_spec().argv)

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """True only while a reviewer process is alive for a review."""
        return self._running

    @property
    def pid(self) -> int | None:
        handle = self._handle
        return getattr(handle, "pid", None) if handle is not None else None

    @property
    def timeout_s(self) -> float:
        return float(self.cfg.get("mod", {}).get("timeout_sec", 30.0))

    # ------------------------------------------------------------------
    # Review lifecycle
    # ------------------------------------------------------------------

    def review(self, req: OutboundRequest, *, timeout_s: float | None = None) -> ModVerdict:
        """Run one isolated review, always tearing the process down first."""
        if not isinstance(req, OutboundRequest):
            return unavailable("invalid request object")
        timeout = self.timeout_s if timeout_s is None else float(timeout_s)

        with self._lock:
            self._teardown_locked()
            try:
                spec = self.build_launch_spec()
                handle = self._process_factory(list(spec.argv))
            except Exception as exc:
                return unavailable(f"launch failed: {type(exc).__name__}")
            if handle is None:
                return unavailable("launch failed: no process handle")

            self._handle = handle
            self._running = True
            try:
                try:
                    healthy = bool(self._health_check(handle, spec))
                except Exception as exc:
                    return unavailable(f"health check error: {type(exc).__name__}")
                if not healthy:
                    return unavailable("health check failed")

                start = self._clock()
                try:
                    raw = self._reviewer_fn(handle, req, spec=spec, timeout_s=timeout)
                except TimeoutError:
                    return unavailable(f"timeout after {timeout:g}s")
                except Exception as exc:
                    return unavailable(f"reviewer error: {type(exc).__name__}")
                elapsed = self._clock() - start
                if elapsed > timeout:
                    return unavailable(f"timeout after {timeout:g}s")

                verdict = _coerce_verdict(raw)
                if verdict is None:
                    return unavailable("malformed verdict")
                return verdict
            finally:
                self._teardown_locked()

    def __call__(self, req: OutboundRequest) -> ModVerdict:
        return self.review(req)

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------

    def _teardown_locked(self) -> None:
        handle = self._handle
        self._handle = None
        self._running = False
        if handle is None:
            return
        try:
            handle.stop()
        except Exception:
            pass
        try:
            if handle.poll() is None:
                handle.kill()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Default (real) transport
    # ------------------------------------------------------------------

    def _default_health_check(self, handle, spec: LaunchSpec) -> bool:
        deadline = time.monotonic() + DEFAULT_HEALTH_TIMEOUT
        url = spec.base_url.rstrip("/") + "/models"
        while True:
            if handle.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(url, timeout=0.5) as resp:
                    if 200 <= resp.status < 300:
                        return True
            except Exception:
                pass
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def _default_reviewer(self, handle, req, *, spec: LaunchSpec, timeout_s: float) -> ModVerdict:
        body = {
            "model": spec.model,
            "messages": [
                {"role": "system", "content": _REVIEWER_SYSTEM_PROMPT},
                {"role": "user", "content": req.to_json()},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "mod_verdict",
                    "schema": MOD_VERDICT_JSON_SCHEMA,
                    "strict": True,
                },
            },
        }
        url = spec.base_url.rstrip("/") + "/chat/completions"
        raw = _mod_post(url, {"Content-Type": "application/json"}, body, timeout=timeout_s)
        content = raw["choices"][0]["message"]["content"]
        return ModVerdict.from_dict(json.loads(content))
