"""OpenAI-compatible stub. A user message "CALL_READ <file>" or "CALL_REPO_MAP <dir>" yields that
tool call (only when the request carries tools); every request and tool result is logged."""
import itertools
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OUT = sys.argv[1]
SEQ = itertools.count(1)


def text(content):
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def log(name, row):
    with open(f"{OUT}/{name}", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send(json.dumps({"object": "list", "data": [{"id": "fake-model", "object": "model",
                                                          "context_length": 200000}]}).encode())

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        msgs = req.get("messages") or [{}]
        tools = [t.get("function", {}).get("name") for t in req.get("tools") or []]
        last = msgs[-1]
        call = None
        if last.get("role") == "tool":
            log("tool_results.jsonl", {"id": last.get("tool_call_id"), "content": text(last.get("content"))[:4000]})
        elif tools and last.get("role") == "user":
            m = re.search(r"CALL_(READ|REPO_MAP|SEARCH) (\S+)", text(last.get("content")))
            if m:
                name, args = {"READ": ("read_file", {"path": m[2]}), "REPO_MAP": ("repo_map", {"path": m[2]}),
                              "SEARCH": ("tool_search", {"queries": ["map python classes and functions overview"]})}[m[1]]
                call = {"id": f"call_{name}_{next(SEQ)}", "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)}}
        log("requests.jsonl", {"tools": tools, "role": last.get("role"), "call": call and call["id"]})
        base = {"id": "x", "created": 1, "model": "fake-model"}
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        finish = "tool_calls" if call else "stop"
        msg = {"role": "assistant", "content": None if call else "HMIG-FAKE-REPLY"}
        if call:
            msg["tool_calls"] = [call]
        if not req.get("stream"):
            body = {**base, "object": "chat.completion", "usage": usage,
                    "choices": [{"index": 0, "finish_reason": finish, "message": msg}]}
            return self.send(json.dumps(body).encode())
        delta = dict(msg)
        if call:
            delta["tool_calls"] = [{"index": 0, **call}]
        chunks = [
            {**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {**base, "object": "chat.completion.chunk", "usage": usage,
             "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
        ]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        self.send(body.encode(), "text/event-stream")


ThreadingHTTPServer(("127.0.0.1", 8099), H).serve_forever()
