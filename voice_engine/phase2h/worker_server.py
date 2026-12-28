"""Loopback HTTP/JSON server wrapping the validated Phase 2H `PersistentIndicF5Worker`.

Runs strictly inside `C:\\Users\\User\\dubsync_voice\\venv` so IndicF5 dependencies never
conflict with Flask's `.venv`. Binds to `127.0.0.1` ONLY (never `0.0.0.0`).

Endpoints:
  GET  /health               -> live worker state, model SHA-256, VRAM, temp, counters
  POST /synthesize           -> serialized FIFO IndicF5 generation (hi/kn only)
  POST /speakers/invalidate  -> explicit speaker cache invalidation
  POST /shutdown             -> graceful shutdown & CUDA VRAM release
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voice_engine.phase2g.config import DEFAULT_HF_CACHE, SUPPORTED_LANGUAGES, THERMAL_HARD_STOP_C  # noqa: E402
from voice_engine.phase2h.protocol import SynthesisJobRequest  # noqa: E402
from voice_engine.phase2h.worker import PersistentIndicF5Worker  # noqa: E402

_CLIENT_ERROR_TYPES = {
    "UnsupportedLanguageError",
    "InvalidInputTextError",
    "ReferenceAudioError",
    "SpeakerIsolationError",
    "UnsupportedConfigurationError",
    "ValueError",
    "AudioValidationError",
}


class WorkerHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, handler_class, worker: PersistentIndicF5Worker, auth_token: Optional[str] = None):
        self.worker = worker
        self.auth_token = (auth_token or "").strip() or None
        super().__init__(server_address, handler_class)


class WorkerRequestHandler(BaseHTTPRequestHandler):
    server: WorkerHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-request stderr spam during health polling
        if self.path == "/health" and len(args) >= 2 and str(args[1]) == "200":
            return
        sys.stdout.write(f"[IndicF5WorkerHTTP] {self.address_string()} - {format % args}\n")
        sys.stdout.flush()

    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self) -> bool:
        expected = self.server.auth_token
        if not expected:
            return True
        header = self.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            self._send_json(401, {"success": False, "error": "Missing worker bearer token."})
            return False
        provided = header[7:].strip()
        if not hmac.compare_digest(expected, provided):
            self._send_json(403, {"success": False, "error": "Invalid worker bearer token."})
            return False
        return True

    def _read_json(self) -> Optional[Dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"success": False, "error": "Invalid Content-Length header."})
            return None
        if length <= 0 or length > 2 * 1024 * 1024:
            self._send_json(400, {"success": False, "error": "Request body empty or exceeds 2 MB limit."})
            return None
        try:
            raw = self.rfile.read(length).decode("utf-8")
            data = json.loads(raw)
        except Exception as exc:
            self._send_json(400, {"success": False, "error": f"Invalid JSON payload: {exc}"})
            return None
        if not isinstance(data, dict):
            self._send_json(400, {"success": False, "error": "JSON body must be an object."})
            return None
        return data

    def do_GET(self) -> None:
        if self.path == "/health":
            h = self.server.worker.health()
            h["supported_languages"] = list(SUPPORTED_LANGUAGES)
            h["primary_profile"] = "balanced"
            h["approved_profiles"] = ["balanced", "high", "max_quality"]
            code = 200 if h.get("state") in ("READY", "BUSY") else 503
            self._send_json(code, {"success": code == 200, "health": h})
            return
        self._send_json(404, {"success": False, "error": f"Unknown endpoint: {self.path}"})

    def do_POST(self) -> None:
        if not self._check_auth():
            return

        if self.path == "/synthesize":
            data = self._read_json()
            if data is None:
                return
            required = ("text", "language", "speaker_id", "reference_audio", "reference_text", "output_path")
            missing = [k for k in required if k not in data]
            if missing:
                self._send_json(400, {"success": False, "error": f"Missing required fields: {missing}"})
                return
            try:
                timeout_s = float(data.get("timeout_seconds", 120.0))
                req = SynthesisJobRequest(
                    text=str(data["text"]),
                    language=str(data["language"]),
                    speaker_id=str(data["speaker_id"]),
                    reference_audio=str(data["reference_audio"]),
                    reference_text=str(data["reference_text"]),
                    output_path=str(data["output_path"]),
                    duration_target=float(data["duration_target"]) if data.get("duration_target") is not None else None,
                    quality_profile=str(data.get("quality_profile") or "balanced"),
                    normalize=bool(data.get("normalize", True)),
                    trim_silence=bool(data.get("trim_silence", False)),
                    seed=int(data["seed"]) if data.get("seed") is not None else None,
                )
            except Exception as exc:
                self._send_json(400, {"success": False, "error": f"Invalid job parameters: {exc}"})
                return

            initial = self.server.worker.submit(req)
            if initial.state == "SUCCEEDED":
                self._send_json(200, {"success": True, "job": initial.to_dict()})
                return
            if initial.state == "THERMAL_ABORTED":
                self._send_json(503, {"success": False, "job": initial.to_dict(), "error": initial.error_message})
                return
            if initial.state == "REJECTED":
                self._send_json(400, {"success": False, "job": initial.to_dict(), "error": initial.error_message})
                return

            final = self.server.worker.wait_for_job(req.job_id, timeout=max(5.0, min(600.0, timeout_s)))
            if final.state == "SUCCEEDED":
                self._send_json(200, {"success": True, "job": final.to_dict()})
            elif final.state == "THERMAL_ABORTED":
                self._send_json(503, {"success": False, "job": final.to_dict(), "error": final.error_message})
            elif final.state == "FAILED" and final.error_type in _CLIENT_ERROR_TYPES:
                self._send_json(400, {"success": False, "job": final.to_dict(), "error": final.error_message})
            else:
                self._send_json(500, {"success": False, "job": final.to_dict(), "error": final.error_message or f"Job ended in state '{final.state}'."})
            return

        if self.path == "/speakers/invalidate":
            length = int(self.headers.get("Content-Length", "0") or 0)
            speaker_id: Optional[str] = None
            if length > 0:
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    speaker_id = body.get("speaker_id") if isinstance(body, dict) else None
                except Exception:
                    pass
            adapter = getattr(self.server.worker, "_adapter", None)
            if adapter is None:
                self._send_json(200, {"success": True, "invalidated": 0})
                return
            count = adapter.speaker_manager.invalidate(speaker_id)
            self._send_json(200, {"success": True, "invalidated": count, "speaker_id": speaker_id})
            return

        if self.path == "/shutdown":
            self._send_json(200, {"success": True, "message": "Graceful worker shutdown initiated."})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return

        self._send_json(404, {"success": False, "error": f"Unknown endpoint: {self.path}"})


def main() -> int:
    parser = argparse.ArgumentParser(description="DubSync AI Phase 2H Loopback IndicF5 Worker Server")
    parser.add_argument("--host", default=os.getenv("INDICF5_WORKER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("INDICF5_WORKER_PORT", "5055")))
    parser.add_argument("--hf-cache", default=str(DEFAULT_HF_CACHE))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-sha256", action="store_true", help="Skip full 1.4GB SHA-256 read on startup (faster dev boot)")
    parser.add_argument("--thermal-stop-c", type=int, default=THERMAL_HARD_STOP_C)
    parser.add_argument("--auth-token", default=os.getenv("INDICF5_WORKER_TOKEN", ""))
    args = parser.parse_args()

    # Safety: refuse binding non-loopback unless explicitly allowed
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(f"Refusing to bind IndicF5 worker to non-loopback host '{args.host}'. Use 127.0.0.1.")

    worker = PersistentIndicF5Worker(
        hf_cache=args.hf_cache,
        device=args.device,
        verify_sha256=not args.no_sha256,
        thermal_hard_stop_c=args.thermal_stop_c,
    )
    print(f"[IndicF5WorkerHTTP] Starting persistent worker on {args.host}:{args.port} (verify_sha256={not args.no_sha256})...", flush=True)
    health = worker.start()
    print(
        f"[IndicF5WorkerHTTP] READY | rev={str(health.get('checkpoint_revision'))[:10]} "
        f"| sha256={str(health.get('checkpoint_sha256'))[:10]} | temp={health['gpu'].get('temp_c')}C",
        flush=True,
    )

    httpd = WorkerHTTPServer((args.host, args.port), WorkerRequestHandler, worker, auth_token=args.auth_token)

    def _sig_handler(signum, frame):
        print(f"\n[IndicF5WorkerHTTP] Signal {signum} received; shutting down gracefully...", flush=True)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    try:
        httpd.serve_forever(poll_interval=0.5)
    finally:
        stop_info = worker.stop(drain=False)
        httpd.server_close()
        print(f"[IndicF5WorkerHTTP] STOPPED cleanly | temps_removed={stop_info.get('temps_removed')} | state={stop_info['health']['state']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
