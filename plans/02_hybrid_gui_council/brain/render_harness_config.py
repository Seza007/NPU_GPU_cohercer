"""Render external harness settings from the canonical common config."""

import argparse
import json
from pathlib import Path

from common.config import load


def render(config: dict | None = None) -> dict[str, dict]:
    cfg = config if config is not None else load()
    brain = cfg["brain"]
    base_url = brain["base_url"].rstrip("/")
    model = brain["model"]
    return {
        "opencode": {
            "$schema": "https://opencode.ai/config.json",
            "provider": {
                "local": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Local llama-server",
                    "options": {"baseURL": base_url},
                    "models": {model: {"name": "Qwen local brain"}},
                }
            },
            "model": f"local/{model}",
        },
        "qwen-code": {
            "modelProviders": {
                "openai": [{
                    "id": "local-llama",
                    "name": "Local llama-server",
                    "baseUrl": base_url,
                    "envKey": "LOCAL_LLM_API_KEY",
                    "models": [{"id": model, "name": "Qwen local brain"}],
                }]
            },
            "model": f"local-llama:{model}",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=("opencode", "qwen-code"))
    parser.add_argument("--output", help="write JSON to this path instead of stdout")
    args = parser.parse_args(argv)
    data = json.dumps(render()[args.tool], indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(data, encoding="utf-8")
    else:
        print(data, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
