"""Render and validate Phase 0 hybrid systemd units (stdlib only)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import sys
from urllib.parse import urlsplit

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.hybrid_config import (  # noqa: E402
    INKLING_QUANT_GIB,
    PreflightMemoryError,
    check_bias_buffer_guard,
    estimate_llama_memory_gib,
    load_hybrid,
    parse_gib,
)

DEFAULT_SLICE = "agent-inference.slice"
DEFAULT_LLAMA_CONFLICT = "flm-serve.service"
DEFAULT_FLM_CONFLICT = "llama-server-hybrid.service"
DEFAULT_MMPROJ_PATH = "/models/mmproj-F16.gguf"
DEFAULT_MMPROJ_GIB = 0.60


def _quote_systemd_arg(arg: str | Path | int) -> str:
    s = str(arg).replace("%", "%%").replace("$", "$$")
    if any(c in s for c in " \t\n\r\"'"):
        escaped = s.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return s


def _parse_endpoint(base_url: str, default_scheme_port: int | None = None) -> tuple[str, int]:
    parts = urlsplit(base_url)
    if not parts.hostname:
        raise ValueError(f"base_url must contain a hostname: {base_url!r}")
    port = parts.port
    if port is None:
        if default_scheme_port is not None:
            port = default_scheme_port
        elif parts.scheme == "https":
            port = 443
        else:
            port = 80
    return parts.hostname, port


def _infer_quant(brain: dict, quant: str | None) -> tuple[str, float]:
    valid_quants = [k for k in INKLING_QUANT_GIB if k != "FLM-NPU2"]
    if quant is not None:
        norm = quant.strip().upper().replace("-", "_")
        for key in valid_quants:
            if key.upper().replace("-", "_") == norm:
                return key, INKLING_QUANT_GIB[key]
        raise ValueError(
            f"Unknown Inkling quant {quant!r}; expected one of {', '.join(valid_quants)}"
        )

    haystack = f"{brain.get('gguf_path', '')} {brain.get('model', '')}".upper().replace("-", "_")
    for key in sorted(valid_quants, key=len, reverse=True):
        if key.upper().replace("-", "_") in haystack:
            return key, INKLING_QUANT_GIB[key]
    return "UD-Q3_K_XL", INKLING_QUANT_GIB["UD-Q3_K_XL"]


def _join_systemd_lines(unit_text: str) -> list[str]:
    """Unfold systemd backslash line continuations and strip comments/blank lines."""
    logical_lines: list[str] = []
    buf = ""
    for raw in unit_text.splitlines():
        stripped = raw.strip()
        if not buf and (not stripped or stripped.startswith(("#", ";"))):
            continue
        if raw.rstrip().endswith("\\"):
            buf += raw.rstrip()[:-1] + " "
            continue
        if buf:
            logical_lines.append((buf + raw.lstrip()).strip())
            buf = ""
        else:
            logical_lines.append(stripped)
    if buf:
        logical_lines.append(buf.strip())
    return logical_lines


def render_llama_hybrid_unit(
    cfg: dict | None = None,
    *,
    quant: str | None = None,
    ctx_size: int | None = None,
    ubatch_size: int | None = None,
    cpu_moe_offload: bool = False,
    use_mlock: bool = False,
    fused_indexed_bias_fa: bool = False,
) -> str:
    """Render hardened Lane 1 llama-server-hybrid.service with pre-flight memory guards."""
    using_default_cfg = cfg is None
    resolved_cfg = load_hybrid() if using_default_cfg else cfg
    brain = resolved_cfg.get("brain", {})
    limits = resolved_cfg.get("limits", {})

    quant_name, weights_gib = _infer_quant(brain, quant)

    raw_gguf = str(brain.get("gguf_path", f"/models/Inkling-2-Mini-{quant_name}.gguf"))
    gguf_path_obj = Path(raw_gguf).expanduser()
    if quant is not None and (using_default_cfg or gguf_path_obj.name.startswith("Inkling-2-Mini-")):
        gguf_path = str(gguf_path_obj.with_name(f"Inkling-2-Mini-{quant_name}.gguf"))
    else:
        gguf_path = str(gguf_path_obj)

    eff_fused_fa = fused_indexed_bias_fa or bool(brain.get("fused_indexed_bias_fa", False))
    eff_cpu_moe = cpu_moe_offload or bool(brain.get("cpu_moe_offload", False))
    eff_use_mlock = use_mlock or bool(brain.get("use_mlock", False))

    if ctx_size is None:
        eff_ctx = int(brain.get("ctx_size", 16384))
        eff_ub = int(ubatch_size if ubatch_size is not None else brain.get("ubatch_size", 256))
    else:
        eff_ctx = int(ctx_size)
        if ubatch_size is not None:
            eff_ub = int(ubatch_size)
        elif eff_ctx >= 32768 and not eff_fused_fa:
            eff_ub = 128
        else:
            eff_ub = int(brain.get("ubatch_size", 256))

    kv_k = str(brain.get("kv_type_k", "q8_0"))
    kv_v = str(brain.get("kv_type_v", "q8_0"))
    raw_mmproj = brain.get("mmproj_path", DEFAULT_MMPROJ_PATH)
    mmproj_path = str(Path(raw_mmproj).expanduser()) if raw_mmproj else ""
    mmproj_gib = DEFAULT_MMPROJ_GIB if mmproj_path else 0.0

    # Pre-flight hard guards (bias buffer + memory/mlock budget)
    check_bias_buffer_guard(eff_ctx, eff_ub, fused_indexed_bias_fa=eff_fused_fa)
    slice_max_gib = parse_gib(limits.get("slice_memory_max", "17.5G"))
    report = estimate_llama_memory_gib(
        weights_gib,
        ctx_size=eff_ctx,
        ubatch_size=eff_ub,
        kv_type_k=kv_k,
        kv_type_v=kv_v,
        mmproj_gib=mmproj_gib,
        fused_indexed_bias_fa=eff_fused_fa,
        slice_max_gib=slice_max_gib,
        cpu_moe_offload=eff_cpu_moe,
        use_mlock=eff_use_mlock,
    )
    if eff_use_mlock:
        raise PreflightMemoryError(
            "--mlock is forbidden in hybrid units; council plan requires use_mlock=false"
        )
    if not report.ok:
        detail = "; ".join(report.warnings) or (
            f"Estimated RSS {report.total_gib:.2f} GiB exceeds slice max {report.slice_max_gib:.2f} GiB"
        )
        raise PreflightMemoryError(detail)

    llama_bin = str(Path(brain.get("llama_server_bin", "~/llama.cpp/build/bin/llama-server")).expanduser())
    host, port = _parse_endpoint(str(brain.get("base_url", "http://127.0.0.1:8080/v1")))
    slot_save_path = str(Path(brain.get("slot_save_path", "~/.local/share/admin-agent/slots")).expanduser())
    ngl = int(brain.get("ngl", 99))
    flash_attn = "on" if bool(brain.get("flash_attn", True)) else "off"
    unit_slice = str(brain.get("slice", DEFAULT_SLICE))
    oom_adj = int(brain.get("oom_score_adjust", 300))
    user = str(brain.get("user", os.environ.get("USER") or "admin-agent"))
    group = str(brain.get("group", user))

    exec_parts = [
        _quote_systemd_arg(llama_bin),
        "--model",
        _quote_systemd_arg(gguf_path),
    ]
    if mmproj_path:
        exec_parts.extend(["--mmproj", _quote_systemd_arg(mmproj_path)])
    exec_parts.extend([
        "--host",
        _quote_systemd_arg(host),
        "--port",
        str(port),
        "--ctx-size",
        str(eff_ctx),
        "-ub",
        str(eff_ub),
        "-b",
        str(eff_ub),
        "--jinja",
        "-ngl",
        str(ngl),
        "-fa",
        flash_attn,
        "-ctk",
        _quote_systemd_arg(kv_k),
        "-ctv",
        _quote_systemd_arg(kv_v),
    ])
    if eff_cpu_moe:
        exec_parts.extend(["-ot", "exps=CPU"])
    exec_parts.extend(["--slot-save-path", _quote_systemd_arg(slot_save_path)])

    lines = [
        "[Unit]",
        "Description=Local Computer-Use Agent llama.cpp Server (Lane 1 Hybrid)",
        "After=network-online.target",
        f"Conflicts={DEFAULT_LLAMA_CONFLICT}",
        "",
        "[Service]",
        "Type=simple",
        f"User={user}",
        f"Group={group}",
        f"Slice={unit_slice}",
        f"ExecStart={' '.join(exec_parts)}",
        "MemorySwapMax=4G",
        f"OOMScoreAdjust={oom_adj:+d}",
        "Restart=on-failure",
        "RestartSec=3",
        "NoNewPrivileges=yes",
        "IPAccounting=yes",
        "IPAddressDeny=any",
        "IPAddressAllow=localhost",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
    ]
    return "\n".join(lines) + "\n"


def _render_flm_unit_common(
    *,
    description: str,
    conflicts: str | None,
    flm_bin: str,
    model_tag: str,
    host: str,
    port: int,
    ctx_len: int | None,
    unit_slice: str,
    oom_adj: int,
    user: str,
    group: str,
) -> str:
    exec_parts = [
        _quote_systemd_arg(flm_bin),
        "serve",
        _quote_systemd_arg(model_tag),
        "--host",
        _quote_systemd_arg(host),
        "--port",
        str(port),
    ]
    if ctx_len is not None:
        exec_parts.extend(["--ctx-len", str(ctx_len)])

    cache_dir = _quote_systemd_arg(str(Path("~/.cache/flm").expanduser()))

    unit_lines = [
        "[Unit]",
        f"Description={description}",
        "After=network-online.target",
    ]
    if conflicts:
        unit_lines.append(f"Conflicts={conflicts}")
    unit_lines.extend([
        "",
        "[Service]",
        "Type=simple",
        f"User={user}",
        f"Group={group}",
        f"Slice={unit_slice}",
        f"ExecStart={' '.join(exec_parts)}",
        "MemorySwapMax=4G",
        f"OOMScoreAdjust={oom_adj:+d}",
        "LimitMEMLOCK=infinity",
        "Restart=on-failure",
        "RestartSec=3",
        "IPAddressDeny=any",
        "IPAddressAllow=localhost",
        "IPAccounting=yes",
        "PrivateTmp=yes",
        "ProtectSystem=strict",
        "ProtectHome=read-only",
        "NoNewPrivileges=yes",
        "CapabilityBoundingSet=",
        "RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX",
        "DevicePolicy=closed",
        "DeviceAllow=/dev/accel/accel0 rw",
        "DeviceAllow=/dev/dri/renderD128 rw",
        f"ReadWritePaths={cache_dir} /tmp",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
    ])
    return "\n".join(unit_lines) + "\n"


def render_flm_serve_unit(cfg: dict | None = None) -> str:
    """Render zero-egress sandboxed Lane 2 flm-serve.service."""
    resolved_cfg = load_hybrid() if cfg is None else cfg
    flm = resolved_cfg.get("flm", {})
    if not bool(flm.get("require_zero_egress", True)):
        raise ValueError("FLM units require require_zero_egress=true; zero-egress firewall cannot be disabled")

    flm_bin = str(Path(flm.get("bin", "/usr/local/bin/flm")).expanduser())
    model_tag = str(flm.get("brain_model", "inkling-2:mini"))
    host, port = _parse_endpoint(str(flm.get("base_url", "http://127.0.0.1:52625/v1")), 52625)
    ctx_len = int(flm.get("ctx_size", 16384))
    unit_slice = str(flm.get("slice", DEFAULT_SLICE))
    oom_adj = int(flm.get("oom_score_adjust", 300))
    user = str(flm.get("user", os.environ.get("USER") or "admin-agent"))
    group = str(flm.get("group", user))

    unit_text = _render_flm_unit_common(
        description="Local Computer-Use Agent FastFlowLM Server (Lane 2 - Network Isolated)",
        conflicts=DEFAULT_FLM_CONFLICT,
        flm_bin=flm_bin,
        model_tag=model_tag,
        host=host,
        port=port,
        ctx_len=ctx_len,
        unit_slice=unit_slice,
        oom_adj=oom_adj,
        user=user,
        group=group,
    )
    violations = validate_unit_hardening(unit_text, require_zero_egress=True)
    if violations:
        raise ValueError(f"Rendered flm-serve.service failed hardening check: {'; '.join(violations)}")
    return unit_text


def render_flm_embed_unit(cfg: dict | None = None) -> str:
    """Render zero-egress sandboxed flm-embed.service for embedding-gemma."""
    resolved_cfg = load_hybrid() if cfg is None else cfg
    flm = resolved_cfg.get("flm", {})
    if not bool(flm.get("require_zero_egress", True)):
        raise ValueError("FLM units require require_zero_egress=true; zero-egress firewall cannot be disabled")

    flm_bin = str(Path(flm.get("bin", "/usr/local/bin/flm")).expanduser())
    model_tag = str(flm.get("embed_model", "embed-gemma:300m"))
    host, port = _parse_endpoint(str(flm.get("embed_base_url", "http://127.0.0.1:52626/v1")), 52626)
    unit_slice = str(flm.get("slice", DEFAULT_SLICE))
    oom_adj = int(flm.get("oom_score_adjust", 300))
    user = str(flm.get("user", os.environ.get("USER") or "admin-agent"))
    group = str(flm.get("group", user))

    unit_text = _render_flm_unit_common(
        description="Local Computer-Use Agent FastFlowLM Embedding Server (embedding-gemma - Network Isolated)",
        conflicts=None,
        flm_bin=flm_bin,
        model_tag=model_tag,
        host=host,
        port=port,
        ctx_len=None,
        unit_slice=unit_slice,
        oom_adj=oom_adj,
        user=user,
        group=group,
    )
    violations = validate_unit_hardening(unit_text, require_zero_egress=True)
    if violations:
        raise ValueError(f"Rendered flm-embed.service failed hardening check: {'; '.join(violations)}")
    return unit_text


def validate_unit_hardening(
    unit_text: str,
    *,
    require_zero_egress: bool = False,
    require_conflicts: bool | None = None,
) -> list[str]:
    """Validate systemd unit hardening invariants. Returns a list of violations (empty = valid)."""
    violations: list[str] = []
    directives: dict[str, list[str]] = {}
    for line in _join_systemd_lines(unit_text):
        if line.startswith("[") and line.endswith("]"):
            continue
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        directives.setdefault(key.strip(), []).append(val.strip())

    def _has_exact(key: str, expected: str) -> bool:
        return expected in directives.get(key, [])

    if not _has_exact("Slice", DEFAULT_SLICE):
        violations.append(f"Missing required Slice={DEFAULT_SLICE}")

    if not _has_exact("OOMScoreAdjust", "+300"):
        violations.append("Missing required OOMScoreAdjust=+300")

    exec_lines = directives.get("ExecStart", [])
    exec_tokens: list[str] = []
    for cmd in exec_lines:
        try:
            exec_tokens.extend(shlex.split(cmd))
        except ValueError:
            exec_tokens.extend(cmd.split())
    if "--mlock" in exec_tokens:
        violations.append("Forbidden --mlock flag present in ExecStart")

    exec_joined = " ".join(exec_lines)
    is_embed_unit = ("embed-gemma" in unit_text) or ("flm-embed" in unit_text)
    should_check_conflicts = (not is_embed_unit) if require_conflicts is None else require_conflicts

    if should_check_conflicts:
        conflict_vals = [v for v in directives.get("Conflicts", []) if v]
        conflict_tokens = {tok for val in conflict_vals for tok in val.split()}
        if not conflict_tokens:
            violations.append("Missing mutual Conflicts= directive")
        elif "llama-server" in exec_joined and DEFAULT_LLAMA_CONFLICT not in conflict_tokens:
            violations.append(f"llama-server hybrid unit must declare Conflicts={DEFAULT_LLAMA_CONFLICT}")
        elif "flm" in exec_joined and "serve" in exec_joined and not is_embed_unit:
            if DEFAULT_FLM_CONFLICT not in conflict_tokens:
                violations.append(f"flm-serve unit must declare Conflicts={DEFAULT_FLM_CONFLICT}")

    if require_zero_egress:
        if not _has_exact("IPAddressDeny", "any"):
            violations.append("Missing zero-egress directive IPAddressDeny=any")
        allow_tokens = {tok for val in directives.get("IPAddressAllow", []) for tok in val.split()}
        if "localhost" not in allow_tokens:
            violations.append("Missing zero-egress directive IPAddressAllow=localhost")
        if not _has_exact("IPAccounting", "yes"):
            violations.append("Missing zero-egress directive IPAccounting=yes")
        if not _has_exact("NoNewPrivileges", "yes"):
            violations.append("Missing hardening directive NoNewPrivileges=yes")
        if "" not in directives.get("CapabilityBoundingSet", []):
            violations.append("Missing hardening directive CapabilityBoundingSet= (empty)")
        device_allows = directives.get("DeviceAllow", [])
        if "/dev/accel/accel0 rw" not in device_allows:
            violations.append("Missing required DeviceAllow=/dev/accel/accel0 rw")

    return violations


def active_openai_endpoint(cfg: dict | None = None) -> dict:
    """Return unified OpenAI-compatible {runtime, base_url, model, timeout_s} from cfg['brain']['runtime']."""
    resolved_cfg = load_hybrid() if cfg is None else cfg
    brain = resolved_cfg.get("brain", {})
    flm = resolved_cfg.get("flm", {})
    runtime = str(brain.get("runtime", "llama_cpp"))

    if runtime == "llama_cpp":
        base_url = str(brain.get("base_url", "http://127.0.0.1:8080/v1"))
        model = str(brain.get("model", "inkling-2-mini-ud-q3-k-xl"))
        timeout_s = float(brain.get("timeout_s", brain.get("timeout_sec", 120.0)))
    elif runtime == "flm":
        base_url = str(flm.get("base_url", "http://127.0.0.1:52625/v1"))
        model = str(flm.get("brain_model", "inkling-2:mini"))
        timeout_s = float(
            flm.get("timeout_s", flm.get("timeout_sec", brain.get("timeout_s", brain.get("timeout_sec", 120.0))))
        )
    else:
        raise ValueError(f"Unsupported brain.runtime {runtime!r}; expected 'llama_cpp' or 'flm'")

    return {
        "runtime": runtime,
        "base_url": base_url,
        "model": model,
        "timeout_s": timeout_s,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render and validate Phase 0 hybrid systemd units.")
    parser.add_argument(
        "--unit",
        required=True,
        choices=("llama", "flm", "flm-embed"),
        help="Target systemd unit to render.",
    )
    parser.add_argument("--config", default=None, help="Optional path to hybrid_config.toml")
    parser.add_argument("--quant", default=None, help="Inkling quant override (e.g. UD-Q3_K_XL, UD-IQ4_XS)")
    parser.add_argument("--ctx", type=int, default=None, help="Context size override (e.g. 16384, 32768)")
    parser.add_argument("--ubatch", type=int, default=None, help="Micro-batch size override (-ub)")
    parser.add_argument("--cpu-moe-offload", action="store_true", help="Enable Playbook F3 -ot exps=CPU")
    parser.add_argument("--mlock", action="store_true", help="Request --mlock (expected to fail guards)")
    parser.add_argument("--fused-bias-fa", action="store_true", help="Enable fused GPU indexed-bias FA flag")
    parser.add_argument("--validate", action="store_true", help="Validate rendered unit hardening invariants")
    args = parser.parse_args(argv)

    try:
        cfg = load_hybrid(args.config) if args.config else load_hybrid()
        if args.unit == "llama":
            unit_text = render_llama_hybrid_unit(
                cfg,
                quant=args.quant,
                ctx_size=args.ctx,
                ubatch_size=args.ubatch,
                cpu_moe_offload=args.cpu_moe_offload,
                use_mlock=args.mlock,
                fused_indexed_bias_fa=args.fused_bias_fa,
            )
            require_egress = False
        elif args.unit == "flm":
            unit_text = render_flm_serve_unit(cfg)
            require_egress = True
        else:
            unit_text = render_flm_embed_unit(cfg)
            require_egress = True

        if args.validate:
            violations = validate_unit_hardening(unit_text, require_zero_egress=require_egress)
            if violations:
                for v in violations:
                    print(f"VALIDATION ERROR: {v}", file=sys.stderr)
                return 1
    except (PreflightMemoryError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(unit_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
