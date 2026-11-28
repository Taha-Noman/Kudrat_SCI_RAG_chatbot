"""Forward the private partner demo through an existing single-node SLURM job."""
import argparse
import base64
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock, Thread

ROUTES = {"GET": {"/", "/app.css", "/app.js", "/api/info"}, "POST": {"/api/ask"}}


def worker(port):
    # Each line is one complete request. SLURM carries the stream to this job step.
    for line in sys.stdin:
        method, path, body = json.loads(line)
        conn = HTTPConnection("127.0.0.1", port, timeout=180)
        try:
            conn.request(method, path, base64.b64decode(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            result = [response.status, response.getheader("Content-Type"), base64.b64encode(response.read()).decode()]
        except OSError:
            result = [503, "application/json", base64.b64encode(b'{"error":"GPU demo unavailable."}').decode()]
        finally:
            conn.close()
        print(json.dumps(result), flush=True)


def forward(job, port):
    command = ["srun", "--jobid=" + job, "--overlap", "-n1", "-c1", sys.executable,
               "-B", str(Path(__file__).resolve()), "--worker", "--port", str(port)]
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def relay(self):
            if self.path not in ROUTES[self.command]:
                return self.send_error(404)
            if self.command == "POST" and self.headers.get_content_type() != "application/json":
                return self.send_error(415)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                return self.send_error(400)
            if not 0 <= length <= 100_000:
                return self.send_error(413)
            body = base64.b64encode(self.rfile.read(length)).decode()
            try:
                with lock:
                    print(json.dumps([self.command, self.path, body]), file=step.stdin, flush=True)
                    status, mime, payload = json.loads(step.stdout.readline())
            except (OSError, ValueError):
                return self.send_error(503, "SLURM connection closed")
            data = base64.b64decode(payload)
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        do_GET = relay
        do_POST = relay

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as step:
            def stop_with_job():
                step.wait()
                server.shutdown()
            Thread(target=stop_with_job, daemon=True).start()
            try:
                server.serve_forever()
            finally:
                step.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--job", help="Your running single-node GPU allocation ID")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.port)
    else:
        forward(args.job, args.port)
