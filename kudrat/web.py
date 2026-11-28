"""Loopback-only web interface for a local or GPU-backed partner demo."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from .pipeline import ask, load_index

STATIC = Path(__file__).with_name("static")
ASSETS = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
          "/app.js": ("app.js", "text/javascript")}


def valid_text(value, limit):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= limit


def create_server(models, index, port):
    passages = {row["chunk_id"]: row for row in index[0]}
    inference = Lock()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, body, mime="application/json"):
            if mime == "application/json":
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/info":
                return self.respond(200, {"passages": len(passages),
                                          "sources": len({p["doc_id"] for p in passages.values()})})
            if self.path not in ASSETS:
                return self.respond(404, {"error": "Page not found."})
            filename, mime = ASSETS[self.path]
            self.respond(200, (STATIC / filename).read_bytes(), mime)

        def do_POST(self):
            if self.path != "/api/ask":
                return self.respond(404, {"error": "Page not found."})
            if self.headers.get_content_type() != "application/json":
                return self.respond(415, {"error": "Expected a JSON question."})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 100_000:
                    return self.respond(413, {"error": "Message too large."})
                data = json.loads(self.rfile.read(size))
                question, history = data["question"], data.get("history", [])
                if not valid_text(question, 1500) or not isinstance(history, list) or len(history) > 3:
                    raise ValueError
                for turn in history:
                    if (not isinstance(turn, dict) or set(turn) != {"question", "answer"}
                            or not valid_text(turn["question"], 1500) or not valid_text(turn["answer"], 10000)):
                        raise ValueError
            except (ValueError, KeyError, TypeError, AttributeError):
                return self.respond(400, {"error": "Enter a shorter question or start a new chat."})
            if not inference.acquire(blocking=False):
                return self.respond(429, {"error": "The companion is answering another question. Try again shortly."})
            try:
                answer, refs, trace = ask(models, index, question.strip(), history)
                evidence = []
                for n, chunk_id in enumerate(trace["reranked"], 1):
                    row = passages[chunk_id]
                    label = f"S{n}"
                    evidence.append(dict(label=label, cited=label in refs, **{k: row[k] for k in
                                         ("title", "organisation", "text", "pages", "section", "publication_date", "url")}))
                result = dict(answer=answer, query=trace["query"], retrieved=len(trace["retrieved"]), evidence=evidence)
            except (ValueError, TypeError, KeyError, IndexError):
                return self.respond(422, {"error": "The answer did not pass the response checks. Try rephrasing your question."})
            except RuntimeError:
                return self.respond(503, {"error": "The model could not complete this request. Please try again."})
            finally:
                inference.release()
            self.respond(200, result)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--runtime", choices=("cuda", "local"), default="cuda")
    args = parser.parse_args()
    from .models import Models
    index = load_index()
    if args.runtime == "local":
        from .local_models import LocalModels
        models = LocalModels()
    else:
        models = Models(chat=True)
    with create_server(models, index, args.port) as server:
        print(f"Companion ready at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
