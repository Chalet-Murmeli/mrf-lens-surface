"""Unit tests for CLI commands and standard-library HTTP API routes."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
import urllib.request

from mrf_lens_surface.cli import main as cli_main
from mrf_lens_surface.http_api import OpticsApiApplication, create_http_server
from mrf_lens_surface.optics_replay.service import generate_aspheric_scan_dataset


def _degraded_over_limit_records() -> list[dict[str, object]]:
    """Records whose saturated normalized features make the fixed-lr step overshoot (figure
    degrades) while PV sits uniformly above the hold limit but below the quarantine ceiling."""
    records = [s.to_dict() for s in generate_aspheric_scan_dataset(24, seed=555)]
    degraded: list[dict[str, object]] = []
    for rec in records:
        item = dict(rec)
        for field in ("wheel_rpm", "coil_current_a", "ribbon_height_mm", "immersion_depth_um", "dwell_ms"):
            item[field] = float(item[field]) + 5000.0
        item["rms_removal_nm"] = 0.0
        item["pv_error_nm"] = 200.0
        item["scan_ts"] = float(item["scan_ts"]) + 100.0
        degraded.append(item)
    return degraded


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_demo_outputs_valid_json_with_parity_pass(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "demo")
        self.assertTrue(payload["parity"]["all_passed"])

    def test_cli_bench_and_fault_replay_succeed(self) -> None:
        bench_buf = io.StringIO()
        with redirect_stdout(bench_buf):
            b_code = cli_main(["bench", "--items", "120", "--batches", "6"])
        self.assertEqual(b_code, 0)
        b_data = json.loads(bench_buf.getvalue())
        self.assertEqual(b_data["items"], 120)

        fault_buf = io.StringIO()
        with redirect_stdout(fault_buf):
            f_code = cli_main(["fault-replay"])
        self.assertEqual(f_code, 0)
        f_data = json.loads(fault_buf.getvalue())
        self.assertTrue(f_data["all_passed"])

    def test_api_direct_dispatch_scans_idempotency_and_conflict(self) -> None:
        app = OpticsApiApplication(":memory:")
        try:
            status, health = app.dispatch("GET", "/healthz")
            self.assertEqual(status, 200)
            self.assertEqual(health["status"], "ok")

            status_r, routes_body = app.dispatch("GET", "/routes")
            self.assertEqual(status_r, 200)
            self.assertEqual(len(routes_body["routes"]), 6)

            records = [s.to_dict() for s in generate_aspheric_scan_dataset(16, seed=77)]
            req = json.dumps({"batch_id": "api-batch-1", "records": records}).encode("utf-8")
            s1, body1 = app.dispatch("POST", "/api/optics/scans", req)
            self.assertEqual(s1, 200)
            self.assertFalse(body1["deduplicated"])
            self.assertEqual(body1["calibration_version"], 1)

            # Exact duplicate batch_id returns deduplicated receipt
            s2, body2 = app.dispatch("POST", "/api/optics/scans", req)
            self.assertEqual(s2, 200)
            self.assertTrue(body2["deduplicated"])

            # Conflicting payload under same batch_id returns 409 Conflict
            alt_records = [s.to_dict() for s in generate_aspheric_scan_dataset(16, seed=88)]
            conflict_req = json.dumps({"batch_id": "api-batch-1", "records": alt_records}).encode("utf-8")
            s3, _ = app.dispatch("POST", "/api/optics/scans", conflict_req)
            self.assertEqual(s3, 409)
        finally:
            app.close()

    def test_api_direct_dispatch_recalibrate_rollback_and_reconcile(self) -> None:
        app = OpticsApiApplication(":memory:")
        try:
            r1 = [s.to_dict() for s in generate_aspheric_scan_dataset(16, seed=11)]
            s1, _ = app.dispatch(
                "POST",
                "/api/optics/scans",
                json.dumps({"batch_id": "b1", "records": r1}).encode("utf-8"),
            )
            self.assertEqual(s1, 200)

            r2 = [s.to_dict() for s in generate_aspheric_scan_dataset(16, seed=22, include_outliers=True)]
            s2, b2 = app.dispatch(
                "POST",
                "/api/optics/scans",
                json.dumps({"batch_id": "b2", "records": r2, "recalibrate": True, "expected_version": 1}).encode("utf-8"),
            )
            self.assertEqual(s2, 200)
            self.assertEqual(b2["calibration_version"], 2)

            s_cal, cal_body = app.dispatch("GET", "/api/optics/calibrations")
            self.assertEqual(s_cal, 200)
            self.assertEqual(cal_body["active_version"], 2)

            s_rb, rb_body = app.dispatch(
                "POST",
                "/api/optics/rollback",
                json.dumps({"target_version": 1, "reason": "outlier_fluid"}).encode("utf-8"),
            )
            self.assertEqual(s_rb, 200)
            self.assertEqual(rb_body["rollback"]["target_version"], 1)

            s_rec, rec_body = app.dispatch("GET", "/api/optics/reconcile")
            self.assertEqual(s_rec, 200)
            self.assertEqual(rec_body["summary"]["active_calibration_version"], 1)
            self.assertEqual(rec_body["summary"]["total_active_flags"], 0)
        finally:
            app.close()

    def test_api_direct_dispatch_error_codes(self) -> None:
        app = OpticsApiApplication(":memory:")
        try:
            s404, _ = app.dispatch("GET", "/api/unknown")
            self.assertEqual(s404, 404)
            s400_json, _ = app.dispatch("POST", "/api/optics/scans", b"{bad json")
            self.assertEqual(s400_json, 400)
            s400_empty, _ = app.dispatch("POST", "/api/optics/scans", json.dumps({"batch_id": ""}).encode("utf-8"))
            self.assertEqual(s400_empty, 400)
        finally:
            app.close()

    def test_api_out_of_limit_degraded_batch_never_rewrites_online_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "mrf_gate.sqlite3")
            healthy = [s.to_dict() for s in generate_aspheric_scan_dataset(24, seed=555)]
            degraded = _degraded_over_limit_records()

            app = OpticsApiApplication(db_path)
            try:
                s1, b1 = app.dispatch(
                    "POST", "/api/optics/scans",
                    json.dumps({"batch_id": "gate-base", "records": healthy}).encode("utf-8"),
                )
                self.assertEqual(s1, 200)
                self.assertFalse(b1["model_update_blocked"])
                self.assertEqual(b1["update"]["updated_state"]["step"], 1)
                # Sharded vs full-aperture reduction parity is verified on every commit.
                self.assertTrue(all(r["parity_max_diff"] == 0.0 for r in b1["reconcile"]))

                s2, b2 = app.dispatch(
                    "POST", "/api/optics/scans",
                    json.dumps({"batch_id": "gate-bad", "records": degraded}).encode("utf-8"),
                )
                self.assertEqual(s2, 200)
                self.assertTrue(b2["model_update_blocked"])
                self.assertEqual(sorted(b2["update_gate"]["blocking_lenses"]), ["ASP-L420-001", "ASP-L420-002"])
                # The online model is untouched: no checkpoint, no step increment.
                self.assertIsNone(b2["update"]["checkpoint"])
                self.assertEqual(b2["update"]["updated_state"]["step"], 1)
                self.assertTrue(all(r["decision"] == "HOLD" for r in b2["reconcile"]))
                self.assertTrue(all(r["pv_over_limit"] and r["figure_degraded"] for r in b2["reconcile"]))
                self.assertEqual(len(b2["decisions"]), 2)
            finally:
                app.close()

            # After a restart, the blocked batch replay returns the recorded verdict and the
            # rescan retry still cannot rewrite the model: the block takes effect exactly once.
            app2 = OpticsApiApplication(db_path)
            try:
                s0, b0 = app2.dispatch(
                    "POST", "/api/optics/scans",
                    json.dumps({"batch_id": "gate-base", "records": healthy}).encode("utf-8"),
                )
                self.assertEqual(s0, 200)
                self.assertTrue(b0["deduplicated"])
                self.assertEqual(b0["commit_receipt"]["batch_id"], "gate-base")
                self.assertEqual(b0["checkpoint"]["step"], 1)
                self.assertEqual(len(b0["decisions"]), 2)

                s3, b3 = app2.dispatch(
                    "POST", "/api/optics/scans",
                    json.dumps({"batch_id": "gate-bad", "records": degraded}).encode("utf-8"),
                )
                self.assertEqual(s3, 200)
                self.assertTrue(b3["deduplicated"])
                self.assertTrue(b3["model_update_blocked"])
                self.assertEqual(len(b3["decisions"]), 2)
                self.assertEqual(b3["store_summary"]["checkpoint_step"], 1)
                self.assertEqual(b3["store_summary"]["held_lenses"], ["ASP-L420-001", "ASP-L420-002"])

                # Same batch_id with a different payload is rejected as a conflict.
                alt = [dict(r, pv_error_nm=201.0) for r in degraded]
                s4, _ = app2.dispatch(
                    "POST", "/api/optics/scans",
                    json.dumps({"batch_id": "gate-bad", "records": alt}).encode("utf-8"),
                )
                self.assertEqual(s4, 409)

                # The HOLD conclusions are queryable after the restart.
                s5, b5 = app2.dispatch("GET", "/api/optics/reconcile")
                self.assertEqual(s5, 200)
                self.assertEqual(b5["summary"]["lens_decisions"].get("ASP-L420-001"), "HOLD")
                blocked = [d for d in b5["decisions"] if d["model_update_blocked"]]
                self.assertEqual(len(blocked), 2)
                self.assertTrue(all(d["decision"] == "HOLD" for d in blocked))
            finally:
                app2.close()

    def test_api_missing_outer_ring_blocks_full_release_but_allows_local(self) -> None:
        app = OpticsApiApplication(":memory:")
        try:
            records = []
            for idx, sample in enumerate(generate_aspheric_scan_dataset(8, seed=901, lens_count=1)):
                item = sample.to_dict()
                item["lens_serial"] = "ASP-L900-007"
                item["annulus_zone"] = "Z01_CENTER" if idx % 2 == 0 else "Z02_MID"
                records.append(item)
            s, body = app.dispatch(
                "POST", "/api/optics/scans",
                json.dumps({"batch_id": "partial-scan-1", "records": records}).encode("utf-8"),
            )
            self.assertEqual(s, 200)
            self.assertFalse(body["model_update_blocked"])
            self.assertIsNotNone(body["update"]["checkpoint"])
            report = body["reconcile"][0]
            self.assertEqual(report["decision"], "LOCAL_RELEASE")
            self.assertEqual(report["release_scope"], "LOCAL")
            self.assertFalse(report["full_release_allowed"])
            self.assertEqual(report["missing_outer_zones"], ["Z03_OUTER", "Z04_MARGIN"])
            self.assertEqual(report["usable_zones"], ["Z01_CENTER", "Z02_MID"])

            s_rec, rec_body = app.dispatch("GET", "/api/optics/reconcile?lens_serial=ASP-L900-007")
            self.assertEqual(s_rec, 200)
            self.assertEqual(rec_body["summary"]["lens_decisions"].get("ASP-L900-007"), "LOCAL_RELEASE")
            self.assertEqual(rec_body["summary"]["locally_released_lenses"], ["ASP-L900-007"])
            self.assertEqual(len(rec_body["decisions"]), 1)
            self.assertEqual(rec_body["decisions"][0]["release_scope"], "LOCAL")
        finally:
            app.close()

    def test_api_reconcile_history_stays_traceable_after_rollback(self) -> None:
        app = OpticsApiApplication(":memory:")
        try:
            healthy = [s.to_dict() for s in generate_aspheric_scan_dataset(24, seed=555)]
            s1, _ = app.dispatch(
                "POST", "/api/optics/scans",
                json.dumps({"batch_id": "hist-base", "records": healthy}).encode("utf-8"),
            )
            self.assertEqual(s1, 200)
            # Upgrade to calibration v2 with a healthy batch, then a degraded over-limit batch
            # is blocked under v2 so its HOLD verdicts belong to the newer calibration.
            s2, b2 = app.dispatch(
                "POST", "/api/optics/scans",
                json.dumps({"batch_id": "hist-v2", "records": healthy, "recalibrate": True, "expected_version": 1}).encode("utf-8"),
            )
            self.assertEqual(s2, 200)
            self.assertEqual(b2["calibration_version"], 2)
            degraded = _degraded_over_limit_records()
            s3, b3 = app.dispatch(
                "POST", "/api/optics/scans",
                json.dumps({"batch_id": "hist-bad", "records": degraded}).encode("utf-8"),
            )
            self.assertEqual(s3, 200)
            self.assertTrue(b3["model_update_blocked"])
            self.assertEqual(len(b3["decisions"]), 2)

            s_rb, rb_body = app.dispatch(
                "POST", "/api/optics/rollback",
                json.dumps({"target_version": 1, "reason": "degraded_fluid"}).encode("utf-8"),
            )
            self.assertEqual(s_rb, 200)
            self.assertEqual(rb_body["rollback"]["deactivated_decisions"], 4)

            s_rec, rec_body = app.dispatch("GET", "/api/optics/reconcile")
            self.assertEqual(s_rec, 200)
            self.assertEqual(rec_body["summary"]["held_lenses"], [])
            self.assertEqual(len(rec_body["decisions"]), 2)
            self.assertTrue(all(d["decision"] == "RELEASE" for d in rec_body["decisions"]))

            s_hist, hist_body = app.dispatch("GET", "/api/optics/reconcile?include_history=1")
            self.assertEqual(s_hist, 200)
            history = hist_body["decision_history"]
            self.assertEqual(len(history), 6)
            inactive = [d for d in history if not d["active"]]
            self.assertEqual(len(inactive), 4)
            self.assertTrue(all(d["calibration_version"] == 2 for d in inactive))
            holds = [d for d in inactive if d["decision"] == "HOLD"]
            self.assertEqual(len(holds), 2)
            self.assertTrue(all(d["model_update_blocked"] for d in holds))
        finally:
            app.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        app = OpticsApiApplication(":memory:")
        server = create_http_server("127.0.0.1", 0, app)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            app.close()


if __name__ == "__main__":
    unittest.main()
