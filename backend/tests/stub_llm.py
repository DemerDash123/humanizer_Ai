"""Tiny OpenAI-compatible stub server used ONLY by automated end-to-end tests.

It applies a few deterministic edits so the UI diff/accept/reject flow can be tested without a
real model. It is never used by the application itself.
"""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(b'{"data":[{"id":"stub"}]}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body["messages"][-1]["content"].split("ORIGINAL:\n", 1)[-1]
        for a, b in [(r"\bAdditionally, ", "Also, "), (r"\bFurthermore, ", "What is more, "), (r"\butilize\b", "use"),
                     (r"\bcrucial\b", "key"), (r"\bplays a key role in\b", "matters for"), (r"\bIn conclusion, ", "")]:
            text = re.sub(a, b, text)
        # guarantee at least one visible edit per paragraph so the diff UI can be exercised
        text = "\n\n".join(re.sub(r"^(\w+)", lambda m: m.group(1).upper(), p, count=1) for p in text.split("\n\n"))
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": text}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(out)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 11999), H).serve_forever()
