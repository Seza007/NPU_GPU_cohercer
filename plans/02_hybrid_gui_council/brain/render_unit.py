"""Render the unit template from common.config [brain]."""
from pathlib import Path
from urllib.parse import urlsplit
from common.config import load

TEMPLATE = Path(__file__).with_name("llama-server.service")


def _quote_systemd_arg(arg: str | Path | int) -> str:
    s = str(arg).replace("%", "%%").replace("$", "$$")
    if any(c in s for c in " \t\n\r\"'"):
        escaped = s.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return s


def render(config=None) -> str:
    brain = (config or load()).get("brain", {})
    parts = urlsplit(brain["base_url"])
    if not parts.hostname:
        raise ValueError("brain.base_url must contain a hostname")
    values = {
        "gguf_path": _quote_systemd_arg(brain["gguf_path"]),
        "host": _quote_systemd_arg(parts.hostname),
        "port": parts.port or (443 if parts.scheme == "https" else 80),
        "ctx_size": brain["ctx_size"],
        "slot_save_path": _quote_systemd_arg(str(Path(brain["slot_save_path"]).expanduser())),
    }
    return TEMPLATE.read_text().format(**values)


if __name__ == "__main__":
    print(render(), end="")
