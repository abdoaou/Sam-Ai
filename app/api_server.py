#!/usr/bin/env python3
"""Local HTTP bridge so MindBalance can run Sam check-in sessions.

Sam stays on this machine. MindBalance calls these endpoints from its API.
The patient interview and the provisional clinician brief are produced by
SamSessionEngine (chat model, safety guard, assessor, encrypted local memory).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.llm_local import LocalLLMClient, SamSessionEngine
from app.memory import SessionMemoryStore
from app.safety import SafetyGuard

DEFAULT_CHAT_GGUF = ROOT_DIR / "checkpoints" / "sam-chat" / "sam-chat-q4_k_m.gguf"
DEFAULT_ASSESSOR_GGUF = ROOT_DIR / "checkpoints" / "sam-assessor" / "sam-assessor-q4_k_m.gguf"


class SessionHub:
    def __init__(self, llm: LocalLLMClient) -> None:
        self.llm = llm
        self.memory = SessionMemoryStore()
        self.safety = SafetyGuard()
        self.lock = threading.Lock()
        self.engines: dict[str, SamSessionEngine] = {}
        self.open_users: set[str] = set()

    def _engine(self, user_id: str) -> SamSessionEngine:
        engine = self.engines.get(user_id)
        if engine is None:
            engine = SamSessionEngine(llm=self.llm, memory=self.memory, safety=self.safety)
            self.engines[user_id] = engine
        return engine

    def start(self, user_id: str) -> dict[str, Any]:
        with self.lock:
            engine = self._engine(user_id)
            session_number, opening = engine.start_session(user_id)
            self.open_users.add(user_id)
            return {
                "userId": user_id,
                "session": session_number,
                "reply": opening,
                "transcript": list(engine.transcript),
                "crisis": False,
            }

    def message(self, user_id: str, text: str) -> dict[str, Any]:
        with self.lock:
            engine = self._engine(user_id)
            if user_id not in self.open_users or not engine.transcript:
                raise ValueError("Start a check-in before sending a message.")
            reply, safety = engine.handle_user_message(text)
            return {
                "userId": user_id,
                "session": engine.session_number,
                "reply": reply,
                "crisis": bool(safety.triggered),
                "transcript": list(engine.transcript),
            }

    def end(self, user_id: str) -> dict[str, Any]:
        with self.lock:
            engine = self._engine(user_id)
            if user_id not in self.open_users:
                raise ValueError("Start a check-in before ending it.")
            if not any(item.get("role") == "user" for item in engine.transcript):
                raise ValueError("Share at least one message before ending the check-in.")
            report = engine.end_session()
            self.open_users.discard(user_id)
            engine.transcript = []
            payload = report.model_dump()
            return {
                "userId": user_id,
                "session": report.session,
                "riskLevel": report.risk_level,
                "report": payload,
            }

    def current(self, user_id: str) -> dict[str, Any]:
        with self.lock:
            engine = self.engines.get(user_id)
            if engine is None or user_id not in self.open_users or not engine.transcript:
                return {"active": False, "transcript": []}
            return {
                "active": True,
                "session": engine.session_number,
                "transcript": list(engine.transcript),
                "crisis": engine.crisis_triggered,
            }


HUB: SessionHub | None = None


class SamHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/health":
            assert HUB is not None
            self._send(
                200,
                {
                    "success": True,
                    "backend": HUB.llm.backend,
                    "message": "Sam check-in service is running",
                },
            )
            return
        self._send(404, {"success": False, "error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        assert HUB is not None
        path = urlparse(self.path).path
        try:
            body = self._read_json()
            user_id = str(body.get("userId") or "").strip()
            if path != "/health" and not user_id:
                self._send(400, {"success": False, "error": "userId is required"})
                return

            if path == "/v1/sessions/start":
                self._send(200, {"success": True, "data": HUB.start(user_id)})
                return
            if path == "/v1/sessions/current":
                self._send(200, {"success": True, "data": HUB.current(user_id)})
                return
            if path == "/v1/sessions/message":
                text = str(body.get("message") or "").strip()
                if not text:
                    self._send(400, {"success": False, "error": "message is required"})
                    return
                self._send(200, {"success": True, "data": HUB.message(user_id, text)})
                return
            if path == "/v1/sessions/end":
                self._send(200, {"success": True, "data": HUB.end(user_id)})
                return

            self._send(404, {"success": False, "error": "Not found"})
        except ValueError as err:
            self._send(400, {"success": False, "error": str(err)})
        except Exception as err:
            self._send(500, {"success": False, "error": f"Sam could not complete that step: {err}"})


def main(argv: list[str] | None = None) -> int:
    global HUB
    parser = argparse.ArgumentParser(description="Run the Sam HTTP bridge for MindBalance.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "vllm", "llama_cpp", "transformers_4bit", "offline_fallback"],
    )
    parser.add_argument("--chat-gguf", default=str(DEFAULT_CHAT_GGUF))
    parser.add_argument("--assessor-gguf", default=str(DEFAULT_ASSESSOR_GGUF))
    args = parser.parse_args(argv)

    llm = LocalLLMClient(
        backend=args.backend,
        chat_gguf=args.chat_gguf,
        assessor_gguf=args.assessor_gguf,
    )
    HUB = SessionHub(llm)
    server = ThreadingHTTPServer((args.host, args.port), SamHandler)
    print(f"Sam check-in service on http://{args.host}:{args.port} (backend={llm.backend})", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
