"""Load common/config.toml (or $ADMIN_AGENT_CONFIG). Stdlib only."""
from __future__ import annotations

import os
from pathlib import Path
import tomllib

DEFAULT = Path(__file__).with_name("config.toml")
REQUIRED_SECTIONS = ("brain", "npu", "cloud", "paths")


def load(path: str | os.PathLike | None = None) -> dict:
    p = Path(path or os.environ.get("ADMIN_AGENT_CONFIG", DEFAULT)).expanduser()
    try:
        with open(p, "rb") as f:
            cfg = tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Failed to parse TOML configuration at {p}: {exc}") from exc
    except OSError:
        raise

    missing = [sec for sec in REQUIRED_SECTIONS if sec not in cfg or not isinstance(cfg[sec], dict)]
    if missing:
        raise ValueError(
            f"Config at {p} missing required section(s): {', '.join(missing)}"
        )

    for k, v in cfg.get("paths", {}).items():
        if isinstance(v, str):
            cfg["paths"][k] = str(Path(v).expanduser())
    return cfg
