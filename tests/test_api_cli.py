"""Integration tests for CLI commands and domain HTTP API routes."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from urllib import error as urllib_error
from urllib import request as urllib_request

from lfp_tap_accum.cli import main as cli_main
from lfp_tap_accum.http_api import create_http_server
from lfp_tap_accum.pipeline import CathodeAlignmentPipeline, generate_kiln_hopper_stream


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib_request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib_request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib_error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = CathodeAlignmentPipeline(db_path=":memory:")
        self.server = create_http_server("127.0.0.1", 0, self.pipeline)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.pipeline.close()

    def test_healthz_and_routes_catalog(self) -> None:
        status, health = _http_json(f"{self.base}/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["service"], "lfp_tap_accum")

        r_status, routes = _http_json(f"{self.base}/routes")
        self.assertEqual(r_status, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/cathode/hoppers/align", paths)
        self.assertIn("/cathode/ledger", paths)
        self.assertIn("/cathode/shards/retract", paths)
        self.assertIn("/cathode/rules", paths)

    def test_align_idempotent_commit_and_ledger_read(self) -> None:
        rows = [r.to_dict() for r in generate_kiln_hopper_stream(count=24, seed=101)]
        payload = {
            "batch_id": "http-batch-001",
            "recipe_version": "carb-v1",
            "batch_span": 6,
            "readings": rows,
            "verify_parity": True,
        }
        code1, body1 = _http_json(f"{self.base}/cathode/hoppers/align", method="POST", payload=payload)
        self.assertEqual(code1, 200)
        self.assertFalse(body1["receipt"]["duplicate"])
        self.assertTrue(body1["parity_report"]["all_equivalent"])

        code2, body2 = _http_json(f"{self.base}/cathode/hoppers/align", method="POST", payload=payload)
        self.assertEqual(code2, 200)
        self.assertTrue(body2["receipt"]["duplicate"])

        l_code, ledger = _http_json(f"{self.base}/cathode/ledger")
        self.assertEqual(l_code, 200)
        self.assertEqual(ledger["committed_batches"], 1)
        self.assertEqual(ledger["revision"], 1)

    def test_register_rule_optimistic_conflict_and_retract(self) -> None:
        r_code, rule = _http_json(
            f"{self.base}/cathode/rules",
            method="POST",
            payload={
                "recipe_version": "carb-v2",
                "learning_rate": 0.03,
                "ridge_alpha": 0.02,
                "max_grad_norm": 3.5,
                "notes": "high tap density recipe",
            },
        )
        self.assertEqual(r_code, 201)
        self.assertEqual(rule["recipe_version"], "carb-v2")

        rows = [r.to_dict() for r in generate_kiln_hopper_stream(count=18, seed=202)]
        ok_code, _ = _http_json(
            f"{self.base}/cathode/hoppers/align",
            method="POST",
            payload={"batch_id": "http-batch-v2", "recipe_version": "carb-v2", "readings": rows},
        )
        self.assertEqual(ok_code, 200)

        conflict_code, err_body = _http_json(
            f"{self.base}/cathode/hoppers/align",
            method="POST",
            payload={
                "batch_id": "http-batch-stale",
                "recipe_version": "carb-v2",
                "expected_revision": 0,
                "readings": rows,
            },
        )
        self.assertEqual(conflict_code, 409)
        self.assertEqual(err_body["error"], "optimistic_lock_conflict")

        ret_code, ret_body = _http_json(
            f"{self.base}/cathode/shards/retract",
            method="POST",
            payload={"batch_id": "http-batch-v2", "reason": "late_moisture_fault"},
        )
        self.assertEqual(ret_code, 200)
        self.assertTrue(ret_body["retracted"])
        self.assertEqual(ret_body["restored_step_count"], 0)

    def test_same_batch_id_with_changed_hopper_returns_409_without_ledger_mutation(self) -> None:
        rows = [r.to_dict() for r in generate_kiln_hopper_stream(count=20, seed=404)]
        payload = {"batch_id": "http-batch-conflict", "recipe_version": "carb-v1", "readings": rows}
        code, _ = _http_json(f"{self.base}/cathode/hoppers/align", method="POST", payload=payload)
        self.assertEqual(code, 200)

        mutated = list(rows)
        changed = dict(mutated[0])
        changed["oxygen_ppm"] = float(changed["oxygen_ppm"]) + 60.0
        mutated[0] = changed
        conflict_code, err = _http_json(
            f"{self.base}/cathode/hoppers/align",
            method="POST",
            payload={"batch_id": "http-batch-conflict", "recipe_version": "carb-v1", "readings": mutated},
        )
        self.assertEqual(conflict_code, 409)
        self.assertEqual(err["error"], "batch_content_conflict")

        ledger_code, ledger = _http_json(f"{self.base}/cathode/ledger")
        self.assertEqual(ledger_code, 200)
        self.assertEqual(ledger["committed_batches"], 1)
        self.assertEqual(ledger["retracted_batches"], 0)

    def test_recover_endpoint_rebuilds_checkpoint_from_surviving_batches(self) -> None:
        for batch_id, seed in (("rc-1", 1), ("rc-2", 2), ("rc-3", 3)):
            rows = [r.to_dict() for r in generate_kiln_hopper_stream(count=18, seed=seed)]
            code, _ = _http_json(
                f"{self.base}/cathode/hoppers/align",
                method="POST",
                payload={"batch_id": batch_id, "recipe_version": "carb-v1", "readings": rows},
            )
            self.assertEqual(code, 200)
        ret_code, _ = _http_json(
            f"{self.base}/cathode/shards/retract",
            method="POST",
            payload={"batch_id": "rc-2", "reason": "late_moisture_fault"},
        )
        self.assertEqual(ret_code, 200)
        rec_code, report = _http_json(
            f"{self.base}/cathode/ledger/recover", method="POST", payload={"persist": False}
        )
        self.assertEqual(rec_code, 200)
        self.assertEqual(report["batches_replayed"], 2)
        self.assertEqual(report["batches_skipped_retracted"], 1)
        self.assertLess(report["elapsed_ms"], 1000.0)
        self.assertLess(report["peak_kb"], 8.0 * 1024.0)

        _, ledger = _http_json(f"{self.base}/cathode/ledger")
        self.assertEqual(ledger["state"]["weights"], report["weights"])
        self.assertEqual(ledger["state"]["bias"], report["bias"])

    def test_invalid_http_requests_return_clean_status(self) -> None:
        code_404, _ = _http_json(f"{self.base}/unknown/path")
        self.assertEqual(code_404, 404)

        code_400, _ = _http_json(
            f"{self.base}/cathode/hoppers/align",
            method="POST",
            payload={"batch_id": "", "readings": []},
        )
        self.assertEqual(code_400, 400)

    def test_cli_demo_command(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["demo", "--hoppers", "48", "--batch-span", "8"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["mode"], "demo")
        self.assertTrue(data["five_mode_parity_ok"])
        self.assertTrue(data["duplicate_replay_detected"])

    def test_cli_bench_command(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["bench", "--hoppers", "180", "--batch-span", "30"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["mode"], "bench")
        self.assertEqual(data["hoppers"], 180)
        self.assertTrue(data["parity_ok"])
        self.assertGreater(data["throughput_hoppers_per_sec"], 0.0)

    def test_cli_fault_replay_command(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["mode"], "fault-replay")
        self.assertAlmostEqual(data["cancellation_variance"], 1.25, places=10)
        self.assertTrue(data["stale_optimistic_lock_caught"])
        self.assertTrue(data["recipe_version_lock_caught"])
        self.assertTrue(data["extreme_scale_finite"])
        self.assertTrue(data["five_mode_parity_ok"])


if __name__ == "__main__":
    unittest.main()
