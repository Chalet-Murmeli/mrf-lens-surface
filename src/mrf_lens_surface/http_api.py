"""Standard-library ThreadingHTTPServer API for MRF lens surface polishing workflows."""

from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from mrf_lens_surface.dwell_update.contracts import DwellUpdateConfig, DwellUpdateOutcome
from mrf_lens_surface.dwell_update.service import DwellUpdaterService
from mrf_lens_surface.figure_sentry.contracts import FigureSentryConfig
from mrf_lens_surface.figure_sentry.service import FigureSentryService
from mrf_lens_surface.fluid_norm.contracts import FluidNormConfig
from mrf_lens_surface.fluid_norm.service import FluidNormalizerService
from mrf_lens_surface.polish_ckpt.contracts import CalibrationVersionError, CommitConflictError
from mrf_lens_surface.polish_ckpt.service import PolishCheckpointStore
from mrf_lens_surface.ribbon_combine.service import (
    RibbonShardReducer, finalize_partial_sum, reduce_annulus_shard,
)
from mrf_lens_surface.ring_capture.contracts import WindowCutoffConfig
from mrf_lens_surface.ring_capture.service import (
    capture_annulus_stream, compute_payload_digest, parse_scan_records,
)
from mrf_lens_surface.surface_diff.contracts import LensHoldPolicy
from mrf_lens_surface.surface_diff.service import SurfaceDiffService

ROUTE_SPEC: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and active calibration version"},
    {"method": "GET", "path": "/routes", "description": "Registered HTTP routes"},
    {"method": "POST", "path": "/api/optics/scans", "description": "Submit MRF annular scan micro-batch"},
    {"method": "GET", "path": "/api/optics/calibrations", "description": "List versioned fluid calibrations"},
    {"method": "POST", "path": "/api/optics/rollback", "description": "Atomically rollback to an earlier calibration"},
    {"method": "GET", "path": "/api/optics/reconcile", "description": "Reconcile surface drift and held lenses"},
)


class OpticsApiApplication:
    """In-process request router and coordinator backed by SQLite WAL."""

    def __init__(
        self, db_path: str | Path = ":memory:", *, norm_config: FluidNormConfig | None = None,
        dwell_config: DwellUpdateConfig | None = None, sentry_config: FigureSentryConfig | None = None,
        hold_policy: LensHoldPolicy | None = None,
    ) -> None:
        self.store = PolishCheckpointStore(db_path)
        self.normalizer = FluidNormalizerService(self.store, norm_config)
        self.reducer = RibbonShardReducer()
        self.updater = DwellUpdaterService(self.store, dwell_config)
        self.sentry = FigureSentryService(self.store, sentry_config)
        self.diff_service = SurfaceDiffService(self.store, hold_policy)

    def close(self) -> None:
        self.store.close()

    def handle_healthz(self) -> tuple[int, dict[str, Any]]:
        active = self.store.get_active_calibration()
        latest = self.store.get_latest_checkpoint(active.version if active else None)
        return int(HTTPStatus.OK), {
            "status": "ok", "service": "mrf_lens_surface",
            "active_calibration_version": active.version if active else None,
            "checkpoint_step": latest.step if latest else 0,
        }

    def handle_routes(self) -> tuple[int, dict[str, Any]]:
        return int(HTTPStatus.OK), {"routes": list(ROUTE_SPEC)}

    def handle_list_calibrations(self) -> tuple[int, dict[str, Any]]:
        calibrations = [item.to_dict() for item in self.store.list_calibrations()]
        active = self.store.get_active_calibration()
        return int(HTTPStatus.OK), {
            "active_version": active.version if active else None,
            "count": len(calibrations), "calibrations": calibrations,
        }

    def handle_reconcile(self, query_params: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        lens_values = query_params.get("lens_serial")
        lens_serial = lens_values[0].strip() if lens_values and lens_values[0].strip() else None
        history_values = query_params.get("include_history")
        include_history = bool(history_values) and history_values[0].strip().lower() in {"1", "true", "yes"}
        view = self.diff_service.reconcile_view(lens_serial=lens_serial, include_history=include_history)
        body: dict[str, Any] = {
            "summary": view["summary"].to_dict(),
            "active_flags": [f.to_dict() for f in view["active_flags"]],
            "decisions": [d.to_dict() for d in view["decisions"]],
        }
        if include_history:
            body["decision_history"] = [d.to_dict() for d in view["decision_history"]]
        return int(HTTPStatus.OK), body

    def handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "target_version" not in payload:
            return int(HTTPStatus.BAD_REQUEST), {"error": "missing required field 'target_version'"}
        try:
            target_version = int(payload["target_version"])
        except (TypeError, ValueError):
            return int(HTTPStatus.BAD_REQUEST), {"error": "target_version must be an integer"}
        reason = str(payload.get("reason", "api_rollback")).strip() or "api_rollback"
        try:
            receipt = self.store.rollback_to_version(target_version, reason=reason)
        except CalibrationVersionError as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc)}
        return int(HTTPStatus.OK), {"rollback": asdict(receipt)}

    def handle_submit_scans(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_id = str(payload.get("batch_id", "")).strip()
        records = payload.get("records")
        if not batch_id:
            return int(HTTPStatus.BAD_REQUEST), {"error": "missing non-empty 'batch_id'"}
        if not isinstance(records, list) or not records:
            return int(HTTPStatus.BAD_REQUEST), {"error": "'records' must be a non-empty list"}

        cutoff_ts = float(payload["cutoff_ts"]) if payload.get("cutoff_ts") is not None else None
        expected_version = int(payload["expected_version"]) if payload.get("expected_version") is not None else None
        recalibrate = bool(payload.get("recalibrate", False))
        micro_batch_size = max(1, int(payload.get("micro_batch_size", 16)))
        note = str(payload.get("note", "api_calibration"))

        try:
            parsed_samples = parse_scan_records(records)
            captured, cap_stats = capture_annulus_stream(
                parsed_samples, WindowCutoffConfig(cutoff_ts=cutoff_ts, micro_batch_size=micro_batch_size),
            )
            payload_hash = compute_payload_digest(parsed_samples, cutoff_ts=cutoff_ts)
            existing = self.store.find_commit_by_batch_id(batch_id)
            if existing is not None:
                if existing.payload_hash != payload_hash:
                    raise CommitConflictError(f"batch_id '{batch_id}' already committed with different payload")
                ckpt = self.store.get_checkpoint(existing.checkpoint_id)
                prior = self.store.find_decisions_by_batch_id(batch_id)
                return int(HTTPStatus.OK), {
                    "deduplicated": True, "commit_receipt": existing.to_dict(),
                    "checkpoint": ckpt.to_dict() if ckpt else None,
                    "decisions": [d.to_dict() for d in prior],
                    "store_summary": self.diff_service.summarize_store().to_dict(),
                }

            prior_decisions = self.store.find_decisions_by_batch_id(batch_id)
            if prior_decisions:
                if any(d.payload_hash != payload_hash for d in prior_decisions):
                    raise CommitConflictError(f"batch_id '{batch_id}' already adjudicated with different payload")
                # A batch whose model update was blocked stays blocked: replaying it must not
                # rewrite the online model, and the recorded verdict is returned as-is.
                return int(HTTPStatus.OK), {
                    "deduplicated": True,
                    "model_update_blocked": any(d.model_update_blocked for d in prior_decisions),
                    "decisions": [d.to_dict() for d in prior_decisions],
                    "store_summary": self.diff_service.summarize_store().to_dict(),
                }

            active_cal = self.store.get_active_calibration()
            if active_cal is None or recalibrate:
                active_cal = self.normalizer.fit_and_register(captured, note=note, expected_version=expected_version)
                commit_expected = active_cal.version
            else:
                if expected_version is not None and active_cal.version != expected_version:
                    raise CalibrationVersionError(f"expected active version {expected_version}, found {active_cal.version}")
                commit_expected = expected_version if expected_version is not None else active_cal.version

            normalized, norm_report = self.normalizer.normalize_slots(captured, calibration_version=active_cal.version)
            adjusted, sentry_report = self.sentry.arbitrate_and_persist(normalized, batch_id=batch_id, persist_flags=True)
            pre_state = self.updater.load_current_state(active_cal.version)
            sharded_sum, _ = self.reducer.reduce_annulus_sharded(
                adjusted, weights=pre_state.weights, bias=pre_state.bias, calibration_version=active_cal.version,
            )
            full_sum = finalize_partial_sum(reduce_annulus_shard(
                adjusted, weights=pre_state.weights, bias=pre_state.bias,
                calibration_version=active_cal.version, shard_id="verify_full",
            ))
            parity_diff = max(
                abs(sharded_sum.grad_bias - full_sum.grad_bias),
                max((abs(a - b) for a, b in zip(sharded_sum.grad_weights, full_sum.grad_weights)), default=0.0),
            )
            # Evaluate the candidate update purely first: an out-of-limit degraded batch must
            # not rewrite the online dwell model.
            candidate = self.updater.apply_reduction_pure(pre_state, sharded_sum)
            lens_reports = self.diff_service.reconcile_batch(
                adjusted, pre_state=pre_state, post_state=candidate.updated_state,
                sentry_report=sentry_report, parity_max_diff=parity_diff,
            )
            gate = self.diff_service.evaluate_update_gate(lens_reports)
            if gate.blocked:
                outcome = DwellUpdateOutcome(
                    pre_state, pre_state, candidate.raw_grad_norm, candidate.clipped_grad_norm,
                    candidate.was_clipped, candidate.effective_lr,
                )
            else:
                outcome = self.updater.commit_reduction_update(
                    batch_id=batch_id, payload_hash=payload_hash, summary=sharded_sum,
                    cutoff_dropped=cap_stats.cutoff_dropped, expected_version=commit_expected,
                )
            decision_records = self.diff_service.persist_lens_decisions(
                batch_id=batch_id, payload_hash=payload_hash, reports=lens_reports,
                model_update_blocked=gate.blocked, online_checkpoint_step=outcome.updated_state.step,
            )
        except (ValueError, TypeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc)}
        except (CalibrationVersionError, CommitConflictError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc)}

        return int(HTTPStatus.OK), {
            "deduplicated": False, "calibration_version": active_cal.version,
            "model_update_blocked": gate.blocked, "update_gate": gate.to_dict(),
            "capture": {"total_received": cap_stats.total_received, "active_count": cap_stats.active_count,
                        "masked_count": cap_stats.masked_count, "cutoff_dropped": cap_stats.cutoff_dropped},
            "normalization": {"sentinel_repairs": norm_report.sentinel_repairs,
                              "target_dropouts": norm_report.target_dropouts,
                              "zero_variance_channels": list(norm_report.zero_variance_channels)},
            "sentry": sentry_report.to_dict(), "reduction": sharded_sum.to_dict(),
            "update": outcome.to_dict(), "reconcile": [r.to_dict() for r in lens_reports],
            "decisions": [d.to_dict() for d in decision_records],
        }

    def dispatch(self, method: str, raw_path: str, body_bytes: bytes = b"") -> tuple[int, dict[str, Any]]:
        """Route an HTTP request directly in-process for deterministic testing and serving."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper = method.upper()
        if upper == "GET" and path == "/healthz":
            return self.handle_healthz()
        if upper == "GET" and path == "/routes":
            return self.handle_routes()
        if upper == "GET" and path == "/api/optics/calibrations":
            return self.handle_list_calibrations()
        if upper == "GET" and path == "/api/optics/reconcile":
            return self.handle_reconcile(query)
        if upper == "POST" and path in {"/api/optics/scans", "/api/optics/rollback"}:
            try:
                payload = json.loads(body_bytes.decode("utf-8") if body_bytes else "{}")
                if not isinstance(payload, dict):
                    return int(HTTPStatus.BAD_REQUEST), {"error": "JSON body must be an object"}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return int(HTTPStatus.BAD_REQUEST), {"error": f"invalid JSON payload: {exc}"}
            return self.handle_submit_scans(payload) if path == "/api/optics/scans" else self.handle_rollback(payload)
        return int(HTTPStatus.NOT_FOUND), {"error": f"route not found: {upper} {path}"}


def create_http_server(host: str, port: int, app: OpticsApiApplication) -> ThreadingHTTPServer:
    """Bind a ThreadingHTTPServer delegating every request to OpticsApiApplication."""

    class _OpticsRequestHandler(BaseHTTPRequestHandler):
        def _write_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._write_json(*app.dispatch("GET", self.path))

        def do_POST(self) -> None:  # noqa: N802
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b""
            self._write_json(*app.dispatch("POST", self.path, raw_body))

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), _OpticsRequestHandler)
    server.daemon_threads = True
    return server
