"""The local web app: one HTML page plus a small JSON API, standard library only.

  GET  /              the page (static/index.html)
  GET  /api/state     the current session (or none) and, when it is done, results
  GET  /api/results   results over all sessions
  POST /api/start     {"n_items": 120}             start a new session
  POST /api/answer    {"index", "answer", "rt_ms", "word"}  answer the shown word
  POST /api/meaning   {"index", "choice", "rt_ms", "word"}  answer a meaning check
  POST /api/stop      {}                            finish early

The server holds the session in memory, and every answer and every question
shown is appended (and fsynced) to the session's JSONL file before the reply,
so a page reload continues where it was and a server restart, even after a
kill -9, resumes the last unfinished session at the same question. `word` is
the word the page showed; an answer for a different word than the server's
current one is ignored, and the reply makes the page show the current one.
"""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from leveler.learner.vocabtest import storage
from leveler.learner.vocabtest.bank import Bank
from leveler.learner.vocabtest.session import Session, results_view

PAGE = Path(__file__).parent / "static" / "index.html"


class App:
    """The API, independent of HTTP."""

    def __init__(self, bank: Bank, directory: Path, default_items: int):
        self.bank = bank
        self.directory = directory
        self.default_items = default_items
        self.lock = threading.Lock()
        self.session: Session | None = None
        files = storage.session_files(directory)
        if files and not any(e["type"] == "end" for e in storage.read(files[-1])):
            self.session = Session.resume(bank, files[-1], self._history(exclude=files[-1]))

    def _history(self, exclude: Path | None = None) -> storage.Results:
        results = storage.Results()
        for path in storage.session_files(self.directory):
            if path != exclude:
                results.add(storage.read(path))
        return results

    def state(self) -> dict:
        s = self.session
        out = {
            "default_items": self.default_items,
            "sessions": len(storage.session_files(self.directory)),
            "session": s.view() if s else None,
        }
        if s and s.done:
            this = storage.Results()
            this.add(s.events)
            out["results"] = {"session": results_view(this), "all": self.results()}
        return out

    def results(self) -> dict:
        return results_view(storage.load_all(self.directory))

    def start(self, n_items: int) -> None:
        if self.session and not self.session.done:
            self.session.stop()
        n_items = max(5, min(int(n_items), 500))
        self.session = Session.new(self.bank, self.directory, n_items, self._history())

    def answer(self, index: int, answer: str, rt_ms: int, word: str | None = None) -> None:
        if self.session:
            self.session.answer(int(index), answer, int(rt_ms), word)

    def meaning(self, index: int, choice: int, rt_ms: int, word: str | None = None) -> None:
        if self.session:
            self.session.meaning(int(index), int(choice), int(rt_ms), word)

    def stop(self) -> None:
        if self.session:
            self.session.stop()


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode()
            self._send(code, body, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                with app.lock:
                    self._json(app.state())
            elif self.path == "/api/results":
                with app.lock:
                    self._json(app.results())
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                with app.lock:
                    if self.path == "/api/start":
                        app.start(body.get("n_items", app.default_items))
                    elif self.path == "/api/answer":
                        app.answer(
                            body["index"], body["answer"], body.get("rt_ms", 0), body.get("word")
                        )
                    elif self.path == "/api/meaning":
                        app.meaning(
                            body["index"], body["choice"], body.get("rt_ms", 0), body.get("word")
                        )
                    elif self.path == "/api/stop":
                        app.stop()
                    else:
                        self._json({"error": "not found"}, 404)
                        return
                    self._json(app.state())
            except (KeyError, ValueError, TypeError) as e:
                self._json({"error": str(e)}, 400)

        def log_message(self, *args) -> None:  # no per-request logging
            pass

    return Handler


def make_server(app: App, host: str, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(app))


def lan_address() -> str | None:
    """This machine's address on the local network (no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return None
