"""Command-line entrypoint for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .cathode_ledger.contracts import OptimisticLockError
from .hopper_slice.contracts import HopperReading, SinterWindow
from .http_api import create_http_server
from .pipeline import CathodeAlignmentPipeline, generate_kiln_hopper_stream
from .rotary_combine.service import weighted_anchored_sum
from .tap_optimizer.contracts import OptimizerConfig, OptimizerState, RecipeVersionLockError
from .tap_optimizer.service import TapOptimizerService


def _cmd_demo(args: argparse.Namespace) -> dict[str, object]:
    pipeline = CathodeAlignmentPipeline(db_path=":memory:")
    try:
        readings = generate_kiln_hopper_stream(count=args.hoppers, seed=1410, inject_faults=True)
        res = pipeline.align_and_commit_batch(
            "demo-kiln-batch-001", readings, "carb-v1", args.batch_span, verify_parity=True
        )
        replay = pipeline.align_and_commit_batch(
            "demo-kiln-batch-001", readings, "carb-v1", args.batch_span, verify_parity=False
        )
        return {
            "mode": "demo",
            "batch_id": res.receipt.batch_id,
            "revision": res.receipt.revision,
            "duplicate_replay_detected": replay.receipt.duplicate,
            "slice_audit": res.slice_audit.to_dict(),
            "sentinel_summary": res.sentinel_summary.to_dict(),
            "residual_audit": res.residual_audit.to_dict(),
            "five_mode_parity_ok": bool(res.parity_report and res.parity_report.all_equivalent),
            "max_param_diff": res.parity_report.max_param_diff if res.parity_report else None,
            "weights_after": list(res.receipt.step_report.weights_after),
            "bias_after": res.receipt.step_report.bias_after,
        }
    finally:
        pipeline.close()


def _cmd_bench(args: argparse.Namespace) -> dict[str, object]:
    pipeline = CathodeAlignmentPipeline(db_path=":memory:")
    try:
        payload = pipeline.run_benchmark(hoppers=args.hoppers, batch_span=args.batch_span).to_dict()
        payload["mode"] = "bench"
        return payload
    finally:
        pipeline.close()


def _cmd_fault_replay(_args: argparse.Namespace) -> dict[str, object]:
    """Replay numerical, sentinel, version-lock, optimistic-lock, and rollback edge scenarios."""
    pipeline = CathodeAlignmentPipeline(db_path=":memory:")
    try:
        base = 1_000_000_000.0
        _, mean_dec, var_dec = weighted_anchored_sum([base + 1.0, base + 2.0, base + 3.0, base + 4.0])

        stream = generate_kiln_hopper_stream(count=48, seed=2026, inject_faults=True)
        win = SinterWindow(stream[0].sinter_ts_sec, stream[36].sinter_ts_sec)
        res1 = pipeline.align_and_commit_batch("fault-batch-001", stream, "carb-v1", 6, win, verify_parity=True)

        stale_lock_caught = False
        try:
            pipeline.align_and_commit_batch("fault-batch-stale", stream[:12], "carb-v1", 4, expected_revision=0, verify_parity=False)
        except OptimisticLockError:
            stale_lock_caught = True

        opt = TapOptimizerService(OptimizerConfig(feature_dim=4, strict_version_lock=True))
        version_lock_caught = False
        try:
            weighted, _, _, _ = pipeline.prepare_weighted_samples(stream[:8], "carb-v1")
            acc = pipeline.rotary_combine.reduce_slice(weighted)
            opt.accumulate_shard(OptimizerState.initial("carb-v1"), acc, "carb-v2")
        except RecipeVersionLockError:
            version_lock_caught = True

        retract = pipeline.retract_shard("fault-batch-001", "late_hopper_moisture_fault")
        extreme_rows = [
            HopperReading("RCK-01", "EX-1", 100, 1, 1e120, 2.0, 1e-120, 750.0, 1.25),
            HopperReading("RCK-01", "EX-2", 110, 2, 3e120, 2.0, 3e-120, 750.0, 1.30),
        ]
        ep = pipeline.carbon_rescale.fit_and_register(extreme_rows, "carb-extreme")

        return {
            "mode": "fault-replay",
            "cancellation_variance": float(var_dec),
            "cancellation_mean_offset": float(mean_dec - 1_000_000_000),
            "window_clipped_count": res1.slice_audit.window_clipped_count,
            "heavy_tail_retained": res1.sentinel_summary.heavy_tail_retained_count,
            "five_mode_parity_ok": bool(res1.parity_report and res1.parity_report.all_equivalent),
            "stale_optimistic_lock_caught": stale_lock_caught,
            "recipe_version_lock_caught": version_lock_caught,
            "retraction_restored_step": retract.restored_step_count,
            "extreme_scale_finite": (
                ep.spec_for("carbon_coat_ratio").spread > 0.0
                and ep.spec_for("oxygen_ppm").spread > 0.0
                and ep.spec_for("kiln_rpm").is_constant
            ),
        }
    finally:
        pipeline.close()


def _cmd_recover(args: argparse.Namespace) -> dict[str, object]:
    """Exercise shift-handover recovery: book batches, retract one, then replay survivors."""
    pipeline = CathodeAlignmentPipeline(db_path=":memory:")
    try:
        per_batch = max(1, args.hoppers // args.batches)
        for batch_index in range(args.batches):
            readings = generate_kiln_hopper_stream(
                count=per_batch, seed=700 + batch_index, inject_faults=False
            )
            pipeline.align_and_commit_batch(
                f"recover-batch-{batch_index:03d}", readings, "carb-v1",
                max(1, args.batch_span), verify_parity=False,
            )
        retract_id = f"recover-batch-{args.retract_index:03d}"
        retraction = pipeline.retract_shard(retract_id, reason="cli_recover_probe")
        report = pipeline.recover_ledger()
        _, state = pipeline.ledger.load_checkpoint()
        return {
            "mode": "recover",
            "hoppers": per_batch * args.batches,
            "batches_booked": args.batches,
            "retracted_batch": retract_id,
            "retraction": retraction.to_dict(),
            "recovery": report.to_dict(),
            "within_one_second": report.elapsed_ms < 1000.0,
            "within_eight_mb": report.peak_kb < 8.0 * 1024.0,
            "checkpoint_weights": list(state.weights),
            "checkpoint_bias": state.bias,
        }
    finally:
        pipeline.close()


def _cmd_serve(args: argparse.Namespace) -> int:
    pipeline = CathodeAlignmentPipeline(db_path=args.db)
    server = create_http_server(args.host, args.port, pipeline)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        pipeline.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lfp_tap_accum", description="LFP kiln tap density alignment CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    p_demo = sub.add_parser("demo", help="Run end-to-end alignment demo with 5-mode parity check")
    p_demo.add_argument("--hoppers", type=int, default=96)
    p_demo.add_argument("--batch-span", type=int, default=12)
    p_bench = sub.add_parser("bench", help="Benchmark O(N) throughput, P95 latency, and memory")
    p_bench.add_argument("--hoppers", type=int, default=600)
    p_bench.add_argument("--batch-span", type=int, default=32)
    p_recover = sub.add_parser("recover", help="Replay surviving batches after a retraction under time/memory budgets")
    p_recover.add_argument("--hoppers", type=int, default=600)
    p_recover.add_argument("--batches", type=int, default=20)
    p_recover.add_argument("--batch-span", type=int, default=10)
    p_recover.add_argument("--retract-index", type=int, default=7)
    sub.add_parser("fault-replay", help="Replay numerical, locking, and rollback edge scenarios")
    p_serve = sub.add_parser("serve", help="Start HTTP API server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--db", default=os.environ.get("LFP_TAP_DB", ":memory:"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "demo":
        payload = _cmd_demo(args)
    elif args.command == "bench":
        payload = _cmd_bench(args)
    elif args.command == "recover":
        payload = _cmd_recover(args)
    else:
        payload = _cmd_fault_replay(args)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
