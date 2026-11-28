"""Minimal stdlib OpenAI-compatible chat client."""
import json
import urllib.error
import urllib.request


# Upper bound on a chat completion body. Anything larger is rejected unparsed.
MAX_RESPONSE_BYTES = 1 << 20


class ChatError(RuntimeError):
    pass


def _read_capped(response) -> bytes:
    """Read a response body, failing as soon as it exceeds MAX_RESPONSE_BYTES."""
    headers = getattr(response, "headers", None)
    declared = headers.get("Content-Length") if hasattr(headers, "get") else None
    if declared is not None:
        try:
            too_big = int(declared) > MAX_RESPONSE_BYTES
        except (TypeError, ValueError):
            too_big = False
        if too_big:
            raise ChatError("response body exceeds size limit")
    read = getattr(response, "read", None)
    if not callable(read):
        raise ChatError("response is not readable")
    try:
        chunk = read(65536)
        sized = True
    except TypeError:
        # Transports that only expose read() without an amount argument.
        chunk = read()
        sized = False
    chunks = []
    total = 0
    while chunk:
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8")
        total += len(chunk)
        if total > MAX_RESPONSE_BYTES:
            raise ChatError("response body exceeds size limit")
        chunks.append(chunk)
        chunk = read(65536) if sized else b""
    return b"".join(chunks)


def post_json(url: str, headers: dict, body: dict, timeout: float = 30,
              transport=None) -> dict:
    """POST one JSON request using the brain client's OpenAI transport.

    The reply body is size-capped, must decode to a JSON object, and every
    transport response (including urllib HTTPError) is closed on all paths.
    """
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode(),
        headers=headers, method="POST")
    try:
        response = (transport or urllib.request.urlopen)(req, timeout=timeout)
        if hasattr(response, "__enter__"):
            with response as opened:
                raw = _read_capped(opened)
        elif hasattr(response, "read"):
            try:
                raw = _read_capped(response)
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()
        else:
            raw = response
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        result = raw if isinstance(raw, dict) else json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("JSON response must be an object")
        return result
    except urllib.error.HTTPError as exc:
        close = getattr(exc, "close", None)
        if callable(close):
            close()
        raise ChatError(f"HTTP {exc.code}") from None
    except ChatError:
        raise
    except Exception as exc:
        raise ChatError(str(exc)) from exc


def chat(base_url: str, model: str, messages: list[dict], tools: list[dict] | None = None,
         thinking_off: bool = False, timeout: float = 120, transport=None) -> dict:
    body = {"model": model, "messages": messages}
    body["stream"] = False
    if tools is not None:
        body["tools"] = tools
    if thinking_off:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    result = post_json(base_url.rstrip("/") + "/chat/completions",
        {"Content-Type": "application/json"}, body, timeout, transport)
    try:
        message = result["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ChatError("malformed chat completion") from exc
    if not isinstance(message, dict):
        raise ChatError("malformed chat completion")
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list):
        raise ChatError("malformed tool calls")
    for call in calls:
        try:
            fn = call["function"]
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                raise TypeError
            args = fn["arguments"]
            fn["arguments"] = json.loads(args) if isinstance(args, str) else args
            if not isinstance(fn["arguments"], dict):
                raise TypeError
            call.setdefault("id", None)
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ChatError("malformed tool call") from exc
    return {"message": message, "tool_calls": calls}
