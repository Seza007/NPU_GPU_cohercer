"""Guarded launcher builder for ggml-xdna model runs (WP-M4).

Plan: ``docs/rust_qwen4_plan_r2.md`` section 5 (WP-M4) and section 7.1, plus
Neon's sign-off Micro-Fix #1 (``docs/rust_qwen4_plan_r2_neon_signoff.md``).

Pure functions only.  Importing this module performs no file reads, no
environment reads, no ``/proc`` access and no subprocess calls; the systemd
probe in :func:`systemd_run_available` runs lazily and only when called without
an injected probe.

Why a scope at all
------------------
A cgroup v2 memory controller charges a process for its anonymous pages *and*
for the page cache it has faulted in.  ``memory.high`` is the soft ceiling that
throttles the process and lets reclaim evict clean file pages (it is what keeps
CPU-moe experts resident instead of letting PLE churn push them out);
``memory.max`` is the hard ceiling that OOM-kills the process.  A model run
therefore gets a *physical* scope whose size excludes the bytes charged to GTT.

GTT/VRAM charging is **[U]** on this stack: on some kernels amdgpu TTM charges
GTT pages to the owning process' memcg, on others it does not.  If Q6 (step 2)
observes GTT pages charged to the scope, pass ``gtt_charged=True``; then both
``MemoryHigh`` and ``MemoryMax`` shift up by ``gtt_need`` so the GTT pages do
not trip the physical ceiling.  With ``gtt_charged=False`` the scope covers
physical (non-GTT) bytes only.

``MemorySwapMax`` defaults to 2 GiB.  ``MemorySwapMax=0`` is reserved for leak
and soak tests **only**: a model launch that may not swap dies earlier and
noisier than it needs to.

``oom_score_adj=1000`` makes the kernel pick the model process before desktop
or agent processes when the *system-wide* pool runs out, turning a desktop OOM
into a server OOM that a watchdog can observe.

Section 7.1 formula (all values bytes)::

    gtt_need        = GPU weights + GPU KV/state + compute (GTT-resident)
    anon_need       = CPU anon + repack + XDNA host pinned + MOE_RAM_MARGIN_BYTES
    hot_cpu_file    = CPU-moe experts + token_embd (excludes lazy PLE)
    scope_phys      = min(uma_budget - gtt_need,
                          MemAvailable_live - gtt_need - margin)
    refuse unless     scope_phys >= anon_need + hot_cpu_file + margin
    memory_high     = scope_phys - margin            (+ gtt_need if charged)
    memory_max      = scope_phys                     (+ gtt_need if charged)
    memory_swap_max = swap_max                       (2 GiB default, 0 for soak)
    OOMPolicy       = kill
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from typing import Callable, Sequence

GIB = 1024 ** 3

_PROBE_TIMEOUT_SECONDS = 10.0

__all__ = [
    "GIB",
    "GuardedCommand",
    "ScopeLimits",
    "ScopeRefusal",
    "build_guarded_argv",
    "build_guarded_command",
    "calibration_limits",
    "forced_limits",
    "scope_limits",
    "systemd_run_available",
]


@dataclass(frozen=True)
class ScopeLimits:
    """A launchable memory scope: what to hand ``systemd-run -p``.

    ``memory_high_bytes`` is ``None`` for a calibration scope, which renders as
    ``-p MemoryHigh=infinity`` (Q6 step 2: observe the natural high-water mark
    before constraining the process).
    """

    memory_high_bytes: int | None
    memory_max_bytes: int
    memory_swap_max_bytes: int
    scope_phys_bytes: int
    gtt_charged: bool
    oom_policy: str = "kill"
    # ``forced`` marks numeric limits built for a launch whose §7.1 gate
    # failed (--force); ``forced_shortfall_bytes`` is how far it fell short.
    forced: bool = False
    forced_shortfall_bytes: int = 0

    @property
    def ok(self) -> bool:
        """A built scope is launchable; a :class:`ScopeRefusal` answers False."""
        return True

    @property
    def memory_high_unbounded(self) -> bool:
        """True when the scope renders ``MemoryHigh=infinity`` (calibration only)."""
        return self.memory_high_bytes is None


@dataclass(frozen=True)
class ScopeRefusal:
    """The live §7.1 gate failed: there is no physical room for the model.

    ``shortfall_bytes`` is ``required_floor_bytes - scope_phys_bytes``, the
    number of bytes that would have to be freed (or moved out of GTT/CPU
    residency) before the launch fits.
    """

    reason: str
    shortfall_bytes: int
    scope_phys_bytes: int
    required_floor_bytes: int

    @property
    def ok(self) -> bool:
        """Refusals are never launchable."""
        return False

    @property
    def shortfall_gib(self) -> float:
        """The shortfall in GiB, for callers that print a human summary."""
        return self.shortfall_bytes / GIB


@dataclass(frozen=True)
class GuardedCommand:
    """A ready-to-spawn argv plus how much guarding it actually carries.

    ``systemd_used`` is ``False`` when the command fell back to the
    ``oom_score_adj`` wrapper alone; ``fallback_reason`` then holds one line the
    caller prints so the missing cgroup limits are never silent.
    """

    argv: tuple[str, ...]
    systemd_used: bool
    fallback_reason: str | None = None


def _coerce_bytes(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a byte count, got {value!r}")
    if not math.isfinite(float(value)) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return int(value)


def _render_gib(size: int) -> str:
    return f"{size / GIB:.3f} GiB"


def scope_limits(
    uma_budget: int,
    gtt_need: int,
    mem_available_live: int,
    anon_need: int,
    hot_cpu_file: int,
    *,
    margin: int = GIB,
    gtt_charged: bool = False,
    swap_max: int = 2 * GIB,
) -> ScopeLimits | ScopeRefusal:
    """Section 7.1 scope for one launch, or the reason it must not start.

    ``scope_phys`` is the physical memory the scope may hold, whichever cap
    binds: the UMA pool minus the GTT-resident bytes, or live ``MemAvailable``
    minus those bytes minus the free margin.  The launch is refused when the
    result cannot cover the anonymous need, the hot CPU-mapped GGUF bytes and
    the margin.

    ``gtt_charged`` selects the shifted formula: when the kernel charges GTT
    pages to this scope (Neon R4 Micro-Fix #1), **both** ``MemoryHigh`` and
    ``MemoryMax`` grow by ``gtt_need``; otherwise the scope holds physical bytes
    only.
    """
    uma = _coerce_bytes("uma_budget", uma_budget)
    gtt = _coerce_bytes("gtt_need", gtt_need)
    live = _coerce_bytes("mem_available_live", mem_available_live)
    anon = _coerce_bytes("anon_need", anon_need)
    hot = _coerce_bytes("hot_cpu_file", hot_cpu_file)
    margin_bytes = _coerce_bytes("margin", margin)
    swap = _coerce_bytes("swap_max", swap_max)
    charged = bool(gtt_charged)

    scope_phys = min(uma - gtt, live - gtt - margin_bytes)
    required_floor = anon + hot + margin_bytes

    if scope_phys < required_floor:
        shortfall = required_floor - scope_phys
        reason = (
            f"scope_phys {_render_gib(scope_phys)} ({scope_phys} bytes) is below "
            f"the required floor {_render_gib(required_floor)} "
            f"({required_floor} bytes): shortfall {_render_gib(shortfall)} "
            f"({shortfall} bytes). Free MemAvailable or move bytes out of "
            "GTT/CPU residency before launching."
        )
        return ScopeRefusal(
            reason=reason,
            shortfall_bytes=shortfall,
            scope_phys_bytes=scope_phys,
            required_floor_bytes=required_floor,
        )

    gtt_shift = gtt if charged else 0
    memory_high = scope_phys - margin_bytes + gtt_shift
    memory_max = scope_phys + gtt_shift
    if memory_max <= 0 or (margin_bytes > 0 and scope_phys <= margin_bytes):
        shortfall = max(1, (margin_bytes - scope_phys) + 1)
        reason = (
            f"scope_phys {_render_gib(scope_phys)} ({scope_phys} bytes) leaves no "
            f"positive headroom above margin {_render_gib(margin_bytes)} ({margin_bytes} bytes); "
            f"refusing MemoryHigh=0 (shortfall {_render_gib(shortfall)}, {shortfall} bytes)."
        )
        return ScopeRefusal(
            reason=reason,
            shortfall_bytes=shortfall,
            scope_phys_bytes=scope_phys,
            required_floor_bytes=max(required_floor, margin_bytes + 1),
        )

    return ScopeLimits(
        memory_high_bytes=max(0, memory_high),
        memory_max_bytes=memory_max,
        memory_swap_max_bytes=swap,
        scope_phys_bytes=scope_phys,
        gtt_charged=charged,
    )


def calibration_limits(uma_budget: int, *, swap_max: int = 2 * GIB) -> ScopeLimits:
    """Q6 step 2 calibration scope: no ``MemoryHigh``, ``MemoryMax=uma_budget``.

    ``memory_high_bytes=None`` renders as ``-p MemoryHigh=infinity`` so the run
    can reveal its natural high-water mark; ``MemorySwapMax`` keeps the 2 GiB
    default so a leak is measurable rather than fatal.
    """
    uma = _coerce_bytes("uma_budget", uma_budget)
    swap = _coerce_bytes("swap_max", swap_max)
    return ScopeLimits(
        memory_high_bytes=None,
        memory_max_bytes=uma,
        memory_swap_max_bytes=swap,
        scope_phys_bytes=uma,
        gtt_charged=False,
    )


def forced_limits(
    uma_budget: int,
    gtt_need: int,
    mem_available_live: int | None,
    anon_need: int,
    hot_cpu_file: int,
    *,
    margin: int = GIB,
    gtt_charged: bool = False,
    swap_max: int = 2 * GIB,
) -> ScopeLimits:
    """Numeric scope for a launch whose gate failed or could not be checked.

    ``--force`` used to fall back to :func:`calibration_limits`, which renders
    ``MemoryHigh=infinity`` and a ``MemoryMax`` that ignores live memory, so a
    forced run was silently unbounded.  Here both limits stay numeric and keep
    the §7.1 meaning: the scope holds the non-GTT bytes, so ``MemoryMax`` is
    ``scope_phys = min(uma - gtt, MemAvailable - gtt - margin)`` (``uma - gtt``
    alone when ``MemAvailable`` is unreadable), raised to the §7.1 floor
    ``anon + hot + margin`` when the gate failed so the model's own working set
    is not throttled below what it needs.  ``MemoryHigh`` sits one margin below
    ``MemoryMax``.  Both shift up by ``gtt_need`` when GTT is charged to the
    scope.  The shortfall against the floor is recorded in
    ``forced_shortfall_bytes`` (0 when the gate would have passed).
    """
    uma = _coerce_bytes("uma_budget", uma_budget)
    gtt = _coerce_bytes("gtt_need", gtt_need)
    anon = _coerce_bytes("anon_need", anon_need)
    hot = _coerce_bytes("hot_cpu_file", hot_cpu_file)
    margin_bytes = _coerce_bytes("margin", margin)
    swap = _coerce_bytes("swap_max", swap_max)
    charged = bool(gtt_charged)

    scope_phys = uma - gtt
    if mem_available_live is not None:
        live = _coerce_bytes("mem_available_live", mem_available_live)
        scope_phys = min(scope_phys, live - gtt - margin_bytes)
    required_floor = anon + hot + margin_bytes
    shortfall = max(required_floor - scope_phys, 0)
    gtt_shift = gtt if charged else 0
    memory_max = max(scope_phys, required_floor) + gtt_shift
    memory_high = max(memory_max - margin_bytes, 1)
    return ScopeLimits(
        memory_high_bytes=memory_high,
        memory_max_bytes=memory_max,
        memory_swap_max_bytes=swap,
        scope_phys_bytes=scope_phys,
        gtt_charged=charged,
        forced=True,
        forced_shortfall_bytes=shortfall,
    )


def _default_systemd_probe() -> bool:
    try:
        completed = subprocess.run(
            ["systemd-run", "--user", "--scope", "--quiet", "true"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=_PROBE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


def systemd_run_available(probe_fn: Callable[[], bool] | None = None) -> bool:
    """Whether ``systemd-run --user --scope`` works here.

    ``probe_fn`` is injectable so tests and dry runs never touch the host: the
    default probe runs ``systemd-run --user --scope --quiet true`` and returns
    ``False`` when the binary is missing or the scope is rejected.  Any probe
    exception is treated as "unavailable", because a launch must never fail on
    the guard itself.
    """
    probe = _default_systemd_probe if probe_fn is None else probe_fn
    try:
        return bool(probe())
    except Exception:
        return False


def _render_memory_high(value: int | None) -> str:
    return "infinity" if value is None else str(int(value))


def build_guarded_command(
    argv: Sequence[str],
    limits: ScopeLimits,
    *,
    oom_score_adj: int = 1000,
    scope_name: str | None = None,
    use_systemd: bool | None = None,
    enable_oom_policy: bool = True,
) -> GuardedCommand:
    """Wrap ``argv`` in the §7.1 scope and the ``oom_score_adj`` pre-exec.

    The child is never built by string interpolation: every element of ``argv``
    stays one list element through ``exec "$@"``, so paths containing spaces or
    shell metacharacters are preserved byte for byte and no ``shell=True`` is
    involved.

    ``use_systemd=None`` probes :func:`systemd_run_available`; ``True`` forces
    the scope; ``False`` forces the fallback.  On fallback the returned command
    is the ``oom_score_adj`` wrapper alone and ``fallback_reason`` explains the
    missing limits.
    """
    if isinstance(argv, (str, bytes)):
        raise TypeError("argv must be a sequence of arguments, not a single string")
    args = list(argv)
    if not args:
        raise ValueError("argv must contain at least one argument")
    for index, arg in enumerate(args):
        if not isinstance(arg, str):
            raise TypeError(f"argv[{index}] must be str, got {arg!r}")

    if isinstance(oom_score_adj, bool) or not isinstance(oom_score_adj, int):
        raise TypeError(f"oom_score_adj must be an int, got {oom_score_adj!r}")
    if not -1000 <= oom_score_adj <= 1000:
        raise ValueError(
            f"oom_score_adj must be in [-1000, 1000], got {oom_score_adj!r}"
        )

    if isinstance(limits, ScopeRefusal):
        raise ValueError(f"cannot build a guarded argv from a refused scope: {limits.reason}")
    if not isinstance(limits, ScopeLimits):
        raise TypeError(f"limits must be ScopeLimits, got {type(limits).__name__}")

    wrapper = [
        "sh",
        "-c",
        f'echo {oom_score_adj} > /proc/self/oom_score_adj && exec "$@"',
        "sh",
        *args,
    ]

    if use_systemd is None:
        use_systemd = systemd_run_available()

    if not use_systemd:
        return GuardedCommand(
            argv=tuple(wrapper),
            systemd_used=False,
            fallback_reason=(
                "systemd-run --user is unavailable or disabled: launching with "
                "the oom_score_adj wrapper only, without MemoryHigh/MemoryMax/"
                "MemorySwapMax limits"
            ),
        )

    prefix = ["systemd-run", "--user", "--scope", "--quiet"]
    if scope_name:
        prefix += ["--unit", str(scope_name)]
    prefix += [
        "-p",
        f"MemoryHigh={_render_memory_high(limits.memory_high_bytes)}",
        "-p",
        f"MemoryMax={int(limits.memory_max_bytes)}",
        "-p",
        f"MemorySwapMax={int(limits.memory_swap_max_bytes)}",
    ]
    if enable_oom_policy:
        prefix += ["-p", f"OOMPolicy={limits.oom_policy}"]

    return GuardedCommand(argv=tuple(prefix + ["--"] + wrapper), systemd_used=True)


def build_guarded_argv(
    argv: Sequence[str],
    limits: ScopeLimits,
    *,
    oom_score_adj: int = 1000,
    scope_name: str | None = None,
    use_systemd: bool | None = None,
    enable_oom_policy: bool = True,
) -> list[str]:
    """The argv alone, as the plan's signature names it.

    Equivalent to ``list(build_guarded_command(...).argv)``; call
    :func:`build_guarded_command` when the caller also needs ``systemd_used``
    and ``fallback_reason`` to print.
    """
    return list(
        build_guarded_command(
            argv,
            limits,
            oom_score_adj=oom_score_adj,
            scope_name=scope_name,
            use_systemd=use_systemd,
            enable_oom_policy=enable_oom_policy,
        ).argv
    )
