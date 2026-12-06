"""Offline tests: no API key, no Ollama needed. Run: python tests/test_pipeline.py"""
import sys, json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import llm_classify as lc
import pandas as pd

def test_parse():
    assert lc.parse('{"label": "spam", "reason": "x"}') == ("spam", "x")
    assert lc.parse('```json\n{"label": "Not_Spam", "reason": "ok"}\n```') == ("not_spam", "ok")
    assert lc.parse("I think it is spam")[0] == "invalid"
    assert lc.parse('{"label": "maybe"}')[0] == "invalid"

class StubBackend:
    """Flags comments containing 'http' as spam; fails once to test the retry path."""
    model = "stub-model"
    def __init__(self): self.calls, self.failed = 0, False
    def complete(self, system, user):
        self.calls += 1
        if not self.failed:
            self.failed = True
            raise RuntimeError("simulated rate limit")
        return json.dumps({"label": "spam" if "http" in user else "not_spam", "reason": "stub"})

def _run(argv, backend=None, model_name=None):
    sys.argv = ["x"] + argv
    lc.main(backend, model_name)

def test_end_to_end_with_stub():
    lc.time.sleep = lambda s: None
    out = ROOT / "predictions/llm_v1_stub-model_dev.csv"
    assert not out.exists()
    try:
        b = StubBackend(); _run(["--prompt", "v1", "--n", "10"], b)
        df = pd.read_csv(out); assert len(df) == 10 and set(df.pred) <= {"spam", "not_spam"}
        calls = b.calls; _run(["--prompt", "v1", "--n", "10"], b)
        assert b.calls == calls, "re-run should skip finished ids"
    finally:
        out.unlink(missing_ok=True)

def test_ollama_backend_against_fake_server():
    """Spins up a tiny fake Ollama server to check the request/response format of OllamaBackend."""
    seen = {}
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))), path=self.path)
            body = json.dumps({"message": {"role": "assistant", "content": '{"label": "spam", "reason": "fake"}'}}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass
    srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        b = lc.OllamaBackend("llama3.2:3b", f"http://127.0.0.1:{srv.server_port}")
        assert lc.parse(b.complete("sys", "Comment:\nhi")) == ("spam", "fake")
        assert seen["path"] == "/api/chat" and seen["format"] == "json" and seen["options"]["temperature"] == 0
        assert seen["stream"] is False and seen["model"] == "llama3.2:3b"
    finally:
        srv.shutdown()

if __name__ == "__main__":
    test_parse(); test_end_to_end_with_stub(); test_ollama_backend_against_fake_server(); print("all tests passed")
