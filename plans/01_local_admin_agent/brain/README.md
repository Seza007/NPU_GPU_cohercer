# Brain and tool calling

Phase 2 package: provides a llama.cpp user service template, OpenCode and Qwen Code configuration examples, a minimal OpenAI-compatible client, sandboxed file tools, and a synthetic reliability harness. It covers the Phase 2 service, tools field/thinking-off, harness trial, and exit-test checkboxes in `Local Admin Agent — Build Plan.md`.

## Configuration and unit

`render_unit.py` reads `[brain]` through `common.config.load()` and uses the configured GGUF, context size, slot path, and host/port parsed from `base_url`. The template includes the Phase 2 flags exactly: `--jinja -ngl 99 -fa on -ctk q8_0 -ctv q4_0 --mlock --slot-save-path`, plus `MemorySwapMax=0`, `OOMScoreAdjust=-900`, and `LimitMEMLOCK=infinity`. Recent llama.cpp uses `-fa on`; older builds may use another flash-attention option or reject this spelling, so check the installed build's `llama-server --help` before enabling the service.

Preview with `python3 -m brain.render_unit` or `bash brain/install-unit.sh --dry-run`. The script supports `--apply` to copy the rendered unit into the user's systemd config; this package does not run it. `OOMScoreAdjust=-900` below zero may require privileges; use a system unit if the user unit cannot set it.

## Harness configuration

`opencode.json` and `qwen-code-settings.json` follow the harness provider shapes. They are generated snapshots of `[brain]` in `common/config.toml`; render current settings with `python3 -m brain.render_harness_config opencode` or `python3 -m brain.render_harness_config qwen-code`. Pass `--output PATH` to write a file. Local tests check these basic shapes, but application schemas evolve and exact compatibility with installed versions is unverified. The Qwen Code file is a settings snippet; check the installed CLI's schema before merging or relying on it.

`client.py` sends non-streaming OpenAI chat completions requests through stdlib `urllib` by default, or through an injected callable for tests. It forwards tool definitions, accepts tool arguments as JSON strings or decoded objects, supports multiple calls and missing call IDs, and raises `ChatError` for malformed responses. Execution calls send `chat_template_kwargs: {"enable_thinking": false}`, the Qwen3 chat-template control. A server/template that ignores this can instead be prompted with `/no_think`.

## Tools and reliability check

`tools.py` exposes `ls`, `read_file`, and exact-string `edit_file`; each resolves paths beneath an explicit root and rejects escapes. Reads are limited to 1 MiB and reject binary or invalid UTF-8 data. Edits succeed only when the nonempty old text occurs exactly once. `python3 -m brain.toolcall_harness` runs 20 fresh synthetic sandboxes per task (60 total) against the configured live server. `--n N` changes attempts per task (`--attempts N` is an alias); exit status is zero only when all attempts in the selected run pass, which is 60/60 by default. Tests primarily inject a transport callable; a small stdlib `http.server` fake-server test covers real urllib and skips if local socket binding raises `PermissionError`.

Run from the project root:

```sh
python3 -m unittest discover -s brain/tests -t .
bash brain/install-unit.sh --dry-run
bash -n brain/install-unit.sh
```

The user must install/configure a compatible llama.cpp build and the model, inspect the dry-run unit, then manually install and enable the rendered user unit if desired. On the target laptop, check that `llama-server --help` supports the flags, start the server, and run `python3 -m brain.toolcall_harness` to establish the 60/60 Phase 2 exit test. This package performs no hardware/model execution or system changes.
