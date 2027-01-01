"""Run the optional, localhost-only Studio HTTP server."""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from engine import MAX_CSV_BYTES, StudioError, Workspace
from parquet_runs import RunManager, RunRequestError, demo_catalog, load_catalog

DIST = Path(__file__).resolve().parent / "dist"
MAX_REQUEST_BYTES = MAX_CSV_BYTES + 1_000_000
STATIC = {
    "/": ("flow.html", "text/html; charset=utf-8"),
    "/flow": ("flow.html", "text/html; charset=utf-8"),
    "/flow.js": ("flow.js", "text/javascript; charset=utf-8"),
    "/flow.css": ("flow.css", "text/css; charset=utf-8"),
    "/workbench": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/parquet": ("parquet.html", "text/html; charset=utf-8"),
    "/parquet.js": ("parquet.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


class StudioServer(HTTPServer):
    def __init__(self, port, workspace=None, runs=None):
        self.runs = runs
        super().__init__(("127.0.0.1", port), StudioHandler)
        self.workspace = workspace or Workspace()

    def server_close(self):
        try:
            super().server_close()
        finally:
            if self.runs is not None:
                self.runs.close()

    @property
    def hosts(self):
        return {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}"}

    def get_request(self):
        request, address = super().get_request()
        request.settimeout(15)
        return request, address


class StudioHandler(BaseHTTPRequestHandler):
    server: StudioServer

    def log_message(self, *_args):
        # Dataset IDs, user data, paths and request bodies are not logged.
        pass

    def reply(self, status, body, kind):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self'; style-src 'self'; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(body)

    def json(self, status, data):
        self.reply(status, json.dumps(data, allow_nan=False).encode("utf-8"), "application/json")

    def allowed(self):
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if host not in self.server.hosts or (origin is not None and origin != f"http://{host}"):
            self.json(403, {"error": "Studio accepts same-origin localhost requests only."})
            return False
        return True

    def do_GET(self):
        if not self.allowed():
            return
        path = urlsplit(self.path).path
        if path == "/api/parquet":
            self.json(200,self.server.runs.catalog() if self.server.runs else {"enabled":False})
        elif path.startswith("/api/parquet/runs/"):
            if not self.server.runs:
                self.json(404,{"error":"Parquet recipes are not enabled."})
            else:
                try:
                    parts=path.removeprefix("/api/parquet/runs/").split("/")
                    if len(parts)==1:
                        result=self.server.runs.get(parts[0])
                    elif len(parts)==2 and parts[1]=="summary":
                        result=self.server.runs.summary(parts[0])
                    elif len(parts)==2 and parts[1]=="executed-recipe":
                        result=self.server.runs.executed_recipe(parts[0])
                    else:
                        raise RunRequestError("Unknown run export.",404)
                    self.json(200,result)
                except RunRequestError as exc:
                    self.json(exc.status,{"error":str(exc)})
        elif path == "/api/state":
            self.json(200, self.server.workspace.state())
        elif path.startswith("/api/preview/"):
            try:
                self.json(200, self.server.workspace.preview(path.removeprefix("/api/preview/")))
            except StudioError as exc:
                self.json(400, {"error": str(exc)})
        elif path in STATIC:
            filename, content_type = STATIC[path]
            file = DIST / filename
            if not file.is_file():
                self.json(503, {"error": "Build the UI first: npm ci && npm run build"})
            else:
                self.reply(200, file.read_bytes(), content_type)
        else:
            self.json(404, {"error": "Unknown endpoint."})

    def do_POST(self):
        if not self.allowed():
            return
        if self.headers.get("X-Datatrusted-Studio") != "1":
            self.json(403, {"error": "Missing Studio request header."})
            return
        if self.headers.get_content_type() != "application/json":
            self.json(415, {"error": "Expected application/json."})
            return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            length = -1
        if length < 0 or length > MAX_REQUEST_BYTES:
            self.json(413, {"error": "Request size exceeds the Studio limit."})
            return
        try:
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise StudioError("Expected a JSON object.")
            path = urlsplit(self.path).path
            state = self.server.workspace
            if path == "/api/parquet/schemas":
                if not self.server.runs:
                    self.json(404,{"error":"Parquet recipes are not enabled."})
                else:
                    try:
                        self.json(200,self.server.runs.schemas(payload))
                    except RunRequestError as exc:
                        self.json(exc.status,{"error":str(exc)})
                return
            if path == "/api/parquet/runs":
                if not self.server.runs:
                    self.json(404,{"error":"Parquet recipes are not enabled."})
                else:
                    try:
                        self.json(202,self.server.runs.start(payload))
                    except RunRequestError as exc:
                        self.json(exc.status,{"error":str(exc)})
                return
            if self.server.runs and self.server.runs.active():
                self.json(409,{"error":"Wait for the active Parquet recipe before changing the CSV workspace."})
                return
            if path == "/api/demo":
                result = state.demo()
            elif path == "/api/reset":
                state.reset()
                result = state.state()
            elif path == "/api/upload":
                result = state.upload(payload.get("name"), payload.get("csv"), payload.get("delimiter", ","))
            elif path == "/api/filter":
                result = state.filter(payload.get("dataset"), payload.get("column"),
                                      payload.get("operator"), payload.get("value"))
            elif path in ("/api/join/inspect", "/api/join"):
                handler = state.inspect_join if path.endswith("/inspect") else state.join
                result = handler(payload.get("left"), payload.get("right"), payload.get("keys"),
                                 payload.get("how"), payload.get("cardinality"))
            else:
                self.json(404, {"error": "Unknown endpoint."})
                return
            self.json(200, result)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.json(400, {"error": "Malformed JSON."})
        except StudioError as exc:
            self.json(400, {"error": str(exc), **({"plan": exc.report} if exc.report else {})})
        except (TypeError, ValueError, OverflowError):
            self.json(400, {"error": "Invalid operation parameters."})
        except Exception:
            self.json(500, {"error": "Operation failed. No details logged."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--parquet-demo",action="store_true",help="Enable fictional local Parquet recipe demo")
    group.add_argument("--parquet-catalog",type=Path,help="Explicit trusted local Parquet catalog JSON")
    parser.add_argument("--parquet-max-rows",type=int,default=200_000_000)
    args = parser.parse_args()
    if not (DIST / "index.html").exists():
        parser.error("Build the UI first: cd studio && npm ci && npm run build")
    runs=None
    if args.parquet_demo or args.parquet_catalog:
        owner=None
        try:
            if args.parquet_demo:
                sources,owner=demo_catalog()
            else:
                sources=load_catalog(args.parquet_catalog)
            runs=RunManager(sources,demo=args.parquet_demo,owner=owner,max_rows=args.parquet_max_rows)
        except ImportError:
            if owner: owner.cleanup()
            parser.error("Install duckdb==2.0.1 to enable Parquet recipes.")
        except (OSError,ValueError):
            if owner: owner.cleanup()
            parser.error("Could not configure local Parquet sources or row limit.")
    try:
        server=StudioServer(args.port,runs=runs)
    except OSError:
        if runs: runs.close()
        raise
    with server:
        print(f"Datatrusted Studio: http://127.0.0.1:{server.server_port}")
        print("Local in-memory workspace. Stop the process to clear it.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
