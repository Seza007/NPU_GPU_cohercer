import io
import json
import os
import subprocess
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from brain.client import chat, ChatError
from brain import tools
from brain.render_unit import render
from brain.toolcall_harness import main


def response(message, finish_reason="tool_calls"):
    return {"choices": [{"message": message, "finish_reason": finish_reason}]}


class InjectedResponse:
    def __init__(self, body):
        self.body = json.dumps(body).encode()
    def read(self):
        return self.body


class Handler(BaseHTTPRequestHandler):
    mode = "ok"
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][0]["content"]
        if self.mode == "malformed":
            args, name = "{oops", "read_file"
        elif self.mode == "fail":
            args, name = json.dumps({"path": "absent.txt"}), "read_file"
        elif "List" in prompt:
            args, name = json.dumps({"path": "."}), "ls"
        elif "Replace" in prompt:
            args, name = json.dumps({"path": "note.txt", "old": "amber", "new": "violet"}), "edit_file"
        else:
            args, name = json.dumps({"path": "note.txt"}), "read_file"
        payload = response({"tool_calls": [{"id": "c1", "type": "function", "function": {"name": name, "arguments": args}}]})
        data = json.dumps(payload).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def log_message(self, *args):
        pass


class BrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = None
        try:
            cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        except PermissionError:
            return
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/v1"

    @classmethod
    def tearDownClass(cls):
        if cls.server is not None:
            cls.server.shutdown()
            cls.thread.join()
            cls.server.server_close()

    def transport_for(self, data, captured=None):
        def transport(req, timeout):
            if captured is not None:
                captured["request"] = req
                captured["timeout"] = timeout
            return InjectedResponse(data)
        return transport

    def test_client_arguments_string_object_multiple_and_missing_ids(self):
        payload = response({"tool_calls": [
            {"id": "one", "function": {"name": "read_file", "arguments": '{"path":"x"}'}},
            {"function": {"name": "ls", "arguments": {"path": "."}}},
        ]})
        result = chat("http://127.0.0.1:8080/v1", "synthetic", [], transport=self.transport_for(payload))
        self.assertEqual(result["tool_calls"][0]["function"]["arguments"], {"path": "x"})
        self.assertEqual(result["tool_calls"][1]["function"]["arguments"], {"path": "."})
        self.assertIsNone(result["tool_calls"][1]["id"])

    def test_client_thinking_off_payload_and_finish_reason_variants(self):
        for finish in ("stop", "tool_calls", "length", None):
            captured = {}
            result = chat("http://127.0.0.1:8080/v1", "synthetic", [], thinking_off=True,
                          transport=self.transport_for(response({"content": "done"}, finish), captured))
            sent = json.loads(captured["request"].data)
            self.assertIs(sent["stream"], False)
            self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(result["tool_calls"], [])

    def test_client_bad_arguments_and_shape(self):
        payload = response({"tool_calls": [{"function": {"name": "x", "arguments": "{oops"}}]})
        with self.assertRaises(ChatError):
            chat("http://localhost/v1", "synthetic", [], transport=self.transport_for(payload))
        with self.assertRaises(ChatError):
            chat("http://localhost/v1", "synthetic", [], transport=self.transport_for({"choices": []}))

    def test_client_wraps_transport_failure(self):
        def down(req, timeout):
            raise OSError("server down")
        with self.assertRaises(ChatError):
            chat("http://localhost/v1", "synthetic", [], transport=down)

    def test_safe_paths_and_file_limits(self):
        with TemporaryDirectory() as root, TemporaryDirectory() as outside:
            base = Path(root)
            (base / "inside.txt").write_text("synthetic")
            (Path(outside) / "secret.txt").write_text("synthetic outside")
            (base / "out-link").symlink_to(Path(outside), target_is_directory=True)
            for path in ("../outside.txt", str(Path(outside) / "secret.txt"), "out-link/secret.txt"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    tools.read_file(base, path)
            (base / "binary.bin").write_bytes(b"abc\x00def")
            with self.assertRaises(ValueError): tools.read_file(base, "binary.bin")
            (base / "invalid.bin").write_bytes(b"\xff")
            with self.assertRaises(ValueError): tools.read_file(base, "invalid.bin")
            (base / "huge.txt").write_bytes(b"x" * (tools.MAX_READ_BYTES + 1))
            with self.assertRaises(ValueError): tools.read_file(base, "huge.txt")

    def test_edit_requires_one_nonempty_match(self):
        with TemporaryDirectory() as root:
            p = Path(root) / "note.txt"
            p.write_text("alpha alpha")
            self.assertFalse(tools.edit_file(root, "note.txt", "missing", "new"))
            self.assertFalse(tools.edit_file(root, "note.txt", "alpha", "new"))
            self.assertFalse(tools.edit_file(root, "note.txt", "", "new"))
            self.assertEqual(p.read_text(), "alpha alpha")
            p.write_text("alpha beta")
            self.assertTrue(tools.edit_file(root, "note.txt", "alpha", "new"))
            self.assertEqual(p.read_text(), "new beta")

    def test_unit_render_is_deterministic_and_matches_contract(self):
        cfg = {"brain": {"base_url": "http://127.0.0.1:8080/v1", "gguf_path": "/synthetic/model.gguf",
                         "ctx_size": 4096, "slot_save_path": "/synthetic/slots"}}
        unit = render(cfg)
        self.assertEqual(unit, render(cfg))
        for line in ("--jinja -ngl 99 -fa on -ctk q8_0 -ctv q4_0 --mlock --slot-save-path /synthetic/slots",
                     "MemorySwapMax=0", "OOMScoreAdjust=-900", "LimitMEMLOCK=infinity"):
            self.assertIn(line, unit)
        self.assertIn("--model /synthetic/model.gguf", unit)

    def test_json_config_shapes(self):
        brain_dir = Path(__file__).parents[1]
        from brain.render_harness_config import render as render_harness
        from common.config import load as load_config
        cfg = load_config()
        generated = render_harness(cfg)
        opencode = json.loads((brain_dir / "opencode.json").read_text())
        self.assertEqual(opencode, generated["opencode"])
        self.assertEqual(opencode["provider"]["local"]["options"]["baseURL"], cfg["brain"]["base_url"])
        self.assertIn("local/", opencode["model"])
        qwen = json.loads((brain_dir / "qwen-code-settings.json").read_text())
        self.assertEqual(qwen, generated["qwen-code"])
        providers = qwen["modelProviders"]["openai"]
        self.assertIsInstance(providers, list)
        self.assertTrue(providers[0]["baseUrl"].endswith("/v1"))
        self.assertIn("models", providers[0])
        cfg["brain"]["base_url"] = "http://127.0.0.1:8999/v1"
        self.assertEqual(render_harness(cfg)["opencode"]["provider"]["local"]["options"]["baseURL"],
                         "http://127.0.0.1:8999/v1")

    def test_install_script_dry_run(self):
        brain_dir = Path(__file__).parents[1]
        result = subprocess.run(["bash", str(brain_dir / "install-unit.sh"), "--dry-run"],
                                cwd=brain_dir.parent, check=True, capture_output=True, text=True)
        self.assertIn("-fa on", result.stdout)
        self.assertIn("MemorySwapMax=0", result.stdout)

    def test_harness_all_pass_partial_fail_and_server_down_quietly(self):
        all_pass = lambda base, model, task: True
        out = io.StringIO()
        self.assertEqual(main(["--n", "20"], runner=all_pass, output=out), 0)
        self.assertEqual(out.getvalue().splitlines(), ["ls: 20/20 (100%)", "read: 20/20 (100%)",
                                                        "edit: 20/20 (100%)", "overall: 60/60 (100%)"])
        out = io.StringIO()
        calls = {"edit": 0}
        def partial(base, model, task):
            if task == "edit":
                calls[task] += 1
                return calls[task] == 1
            return True
        self.assertEqual(main(["--n", "2"], runner=partial, output=out), 1)
        self.assertEqual(out.getvalue().splitlines()[-1], "overall: 5/6 (83%)")
        out = io.StringIO()
        def down(base, model, task): raise OSError("server down")
        self.assertEqual(main(["--n", "1"], runner=down, output=out), 1)
        self.assertEqual(out.getvalue().splitlines(), ["ls: 0/1 (0%)", "read: 0/1 (0%)",
                                                        "edit: 0/1 (0%)", "overall: 0/3 (0%)"])

    @unittest.skipUnless(True, "conditional server setup is checked at runtime")
    def test_real_urllib_fake_server(self):
        if self.server is None:
            self.skipTest("local socket bind is not permitted")
        Handler.mode = "ok"
        result = chat(self.url, "synthetic", [{"role": "user", "content": "read"}], tools=[])
        self.assertEqual(result["tool_calls"][0]["function"]["arguments"], {"path": "note.txt"})

    def test_real_http_failure_is_quiet_in_harness(self):
        if self.server is None:
            self.skipTest("local socket bind is not permitted")
        import common.config
        Handler.mode = "fail"
        cfg = common.config.load()["brain"]
        out = io.StringIO()
        with patch("brain.toolcall_harness.load", return_value={"brain": {**cfg, "base_url": self.url}}):
            self.assertEqual(main(["--n", "1"], output=out), 1)
        self.assertEqual(out.getvalue(), "ls: 0/1 (0%)\nread: 0/1 (0%)\nedit: 0/1 (0%)\noverall: 0/3 (0%)\n")
        Handler.mode = "ok"


if __name__ == "__main__":
    unittest.main()
