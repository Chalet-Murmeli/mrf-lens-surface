"""Unit tests for CLI commands and standard-library HTTP API routes."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
import urllib.request

from mrf_lens_surface.cli import main as cli_main
from mrf_lens_surface.http_api import OpticsApiApplication, create_http_server
from mrf_lens_surface.optics_replay.service import generate_aspheric_scan_dataset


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
