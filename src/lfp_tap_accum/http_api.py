"""Standard-library ThreadingHTTPServer exposing domain routes for cathode density alignment."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from .cathode_ledger.contracts import BatchContentConflictError, OptimisticLockError
from .hopper_slice.contracts import HopperReading, SinterWindow
from .pipeline import CathodeAlignmentPipeline
from .tap_optimizer.contracts import RecipeVersionLockError

ROUTES_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and SQLite WAL status"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {"method": "POST", "path": "/cathode/hoppers/align", "summary": "Align hopper micro-batches and commit step"},
    {"method": "GET", "path": "/cathode/ledger", "summary": "Inspect checkpoint state and recent batch receipts"},
    {"method": "POST", "path": "/cathode/shards/retract", "summary": "Retract late or invalid shard batch"},
    {"method": "POST", "path": "/cathode/ledger/recover", "summary": "Rebuild checkpoint from surviving booked batches"},
    {"method": "POST", "path": "/cathode/rules", "summary": "Register or update carbonization recipe rule"},
)


class CathodeHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a CathodeAlignmentPipeline instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: CathodeAlignmentPipeline) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, CathodeRequestHandler)


class CathodeRequestHandler(BaseHTTPRequestHandler):
    """JSON request handler for rotary kiln cathode alignment endpoints."""

    server: CathodeHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        parsed = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/healthz":
            rev, state = self.server.pipeline.ledger.load_checkpoint()
            self._send_json(HTTPStatus.OK, {
                "status": "ok",
                "service": "lfp_tap_accum",
                "journal_mode": self.server.pipeline.ledger.journal_mode(),
                "ledger_revision": rev,
                "active_recipe_version": state.recipe_version,
            })
            return
        if parsed.path == "/routes":
            self._send_json(HTTPStatus.OK, {"service": "lfp_tap_accum", "routes": list(ROUTES_CATALOG)})
            return
        if parsed.path == "/cathode/ledger":
            limit = int(parse_qs(parsed.query).get("limit", ["20"])[0])
            self._send_json(HTTPStatus.OK, self.server.pipeline.ledger_snapshot(max(1, min(limit, 200))).to_dict())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": parsed.path})

    def do_POST(self) -> None:  # noqa: N802
        route = urlparse(self.path).path
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)})
            return

        try:
            if route == "/cathode/hoppers/align":
                self._handle_align(body)
            elif route == "/cathode/shards/retract":
                self._handle_retract(body)
            elif route == "/cathode/ledger/recover":
                self._handle_recover(body)
            elif route == "/cathode/rules":
                self._handle_register_rule(body)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": route})
        except OptimisticLockError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)})
        except BatchContentConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "batch_content_conflict", "detail": str(exc)})
        except RecipeVersionLockError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "recipe_version_lock", "detail": str(exc)})
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "resource_not_found", "detail": str(exc)})
        except (ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)})

    def _handle_align(self, body: dict[str, Any]) -> None:
        batch_id = str(body.get("batch_id", "")).strip()
        raw_rows = body.get("readings")
        if not batch_id or not isinstance(raw_rows, list) or not raw_rows:
            raise ValueError("batch_id and non-empty readings list are required")
        readings = [HopperReading.from_dict(item) for item in raw_rows]
        window = (
            SinterWindow(int(body["window_start_sec"]), int(body["window_end_sec"]))
            if "window_start_sec" in body and "window_end_sec" in body
            else None
        )
        expected_rev = int(body["expected_revision"]) if body.get("expected_revision") is not None else None
        result = self.server.pipeline.align_and_commit_batch(
            batch_id=batch_id,
            readings=readings,
            recipe_version=str(body.get("recipe_version", "carb-v1")),
            batch_span=int(body.get("batch_span", 16)),
            window=window,
            shard_id=str(body.get("shard_id", "multi-kiln")),
            expected_revision=expected_rev,
            verify_parity=bool(body.get("verify_parity", True)),
        )
        self._send_json(HTTPStatus.OK, result.to_dict())

    def _handle_retract(self, body: dict[str, Any]) -> None:
        batch_id = str(body.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("batch_id is required")
        outcome = self.server.pipeline.retract_shard(batch_id, str(body.get("reason", "late_hopper_retraction")))
        self._send_json(HTTPStatus.OK, outcome.to_dict())

    def _handle_recover(self, body: dict[str, Any]) -> None:
        persist = bool(body.get("persist", False))
        report = self.server.pipeline.recover_ledger(persist=persist)
        self._send_json(HTTPStatus.OK, report.to_dict())

    def _handle_register_rule(self, body: dict[str, Any]) -> None:
        recipe_version = str(body.get("recipe_version", "")).strip()
        if not recipe_version:
            raise ValueError("recipe_version is required")
        rule = self.server.pipeline.register_rule(
            recipe_version=recipe_version,
            learning_rate=float(body.get("learning_rate", 0.04)),
            ridge_alpha=float(body.get("ridge_alpha", 0.015)),
            max_grad_norm=float(body.get("max_grad_norm", 4.0)),
            notes=str(body.get("notes", "")),
        )
        self._send_json(HTTPStatus.CREATED, rule.to_dict())


def create_http_server(host: str, port: int, pipeline: CathodeAlignmentPipeline) -> CathodeHTTPServer:
    return CathodeHTTPServer((host, port), pipeline)
