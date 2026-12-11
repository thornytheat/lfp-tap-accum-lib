"""Regression tests for replay-based retraction, content-conflict retries, and recovery budgets."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest

from lfp_tap_accum.cathode_ledger import (
    BatchContentConflictError,
    CathodeLedgerService,
    OptimisticLockError,
)
from lfp_tap_accum.hopper_slice.contracts import HopperReading
from lfp_tap_accum.pipeline import CathodeAlignmentPipeline, generate_kiln_hopper_stream
from lfp_tap_accum.rotary_combine.contracts import ShardAccumulator
from lfp_tap_accum.tap_optimizer.contracts import OptimizerConfig, OptimizerState


def _commit(pipeline: CathodeAlignmentPipeline, batch_id: str, seed: int, count: int = 32, span: int = 8):
    rows = generate_kiln_hopper_stream(count=count, seed=seed)
    return pipeline.align_and_commit_batch(
        batch_id, rows, "carb-v1", span, verify_parity=False
    )


class TestRetractionReplaySemantics(unittest.TestCase):
    def test_mid_chain_retraction_equals_training_on_surviving_batches(self) -> None:
        work = CathodeAlignmentPipeline(":memory:")
        reference = CathodeAlignmentPipeline(":memory:")
        seeds = {"B1": 11, "B2": 22, "B3": 33, "B4": 44}
        try:
            for bid, seed in seeds.items():
                _commit(work, bid, seed)
            for bid in ("B1", "B3", "B4"):
                _commit(reference, bid, seeds[bid])

            rev_before, _ = work.ledger.load_checkpoint()
            outcome = work.retract_shard("B2", reason="mid_chain_moisture_fault")
            rev_after, rebuilt = work.ledger.load_checkpoint()
            _, expected = reference.ledger.load_checkpoint()

            self.assertTrue(outcome.retracted)
            self.assertEqual(rev_after, rev_before + 1)
            self.assertEqual(rebuilt.step_count, 3)
            self.assertEqual(rebuilt.weights, expected.weights)
            self.assertEqual(rebuilt.bias, expected.bias)
        finally:
            work.close()
            reference.close()

    def test_second_retraction_does_not_restore_previously_retracted_batch(self) -> None:
        work = CathodeAlignmentPipeline(":memory:")
        reference = CathodeAlignmentPipeline(":memory:")
        seeds = {"B1": 11, "B2": 22, "B3": 33, "B4": 44}
        try:
            for bid, seed in seeds.items():
                _commit(work, bid, seed)
            work.retract_shard("B2")
            work.retract_shard("B4")
            for bid in ("B1", "B3"):
                _commit(reference, bid, seeds[bid])
            _, rebuilt = work.ledger.load_checkpoint()
            _, expected = reference.ledger.load_checkpoint()
            self.assertEqual(rebuilt.weights, expected.weights)
            self.assertEqual(rebuilt.bias, expected.bias)
            self.assertEqual(rebuilt.step_count, 2)
        finally:
            work.close()
            reference.close()

    def test_repeated_retraction_is_idempotent_and_keeps_survivor_state(self) -> None:
        pipeline = CathodeAlignmentPipeline(":memory:")
        try:
            _commit(pipeline, "B1", 1)
            _commit(pipeline, "B2", 2)
            pipeline.retract_shard("B1")
            rev, before = pipeline.ledger.load_checkpoint()
            again = pipeline.retract_shard("B1", reason="duplicate")
            self.assertTrue(again.already_retracted)
            self.assertFalse(again.retracted)
            rev2, after = pipeline.ledger.load_checkpoint()
            self.assertEqual(rev, rev2)
            self.assertEqual(before.weights, after.weights)
        finally:
            pipeline.close()

    def test_retraction_survives_reopen_and_legacy_migration_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "replay.sqlite3"
            pipeline = CathodeAlignmentPipeline(db_path)
            seeds = {"B1": 5, "B2": 6, "B3": 7}
            for bid, seed in seeds.items():
                _commit(pipeline, bid, seed, count=24)
            pipeline.close()

            reopened = CathodeAlignmentPipeline(db_path)
            try:
                report = reopened.recover_ledger()
                self.assertEqual(report.batches_replayed, 3)
                rev, live = reopened.ledger.load_checkpoint()
                self.assertEqual(report.weights, live.weights)
                self.assertEqual(report.bias, live.bias)

                reopened.retract_shard("B2")
                reference = CathodeAlignmentPipeline(":memory:")
                try:
                    _commit(reference, "B1", 5, count=24)
                    _commit(reference, "B3", 7, count=24)
                    _, rebuilt = reopened.ledger.load_checkpoint()
                    _, expected = reference.ledger.load_checkpoint()
                    self.assertEqual(rebuilt.weights, expected.weights)
                    self.assertEqual(rebuilt.bias, expected.bias)
                finally:
                    reference.close()
            finally:
                reopened.close()

    def test_replay_uses_per_batch_optimizer_hyperparameters(self) -> None:
        work = CathodeAlignmentPipeline(":memory:")
        reference = CathodeAlignmentPipeline(":memory:")
        try:
            work.register_rule("carb-v2", 0.025, 0.02, 3.5)
            reference.register_rule("carb-v2", 0.025, 0.02, 3.5)
            _commit(work, "A", 1, count=24)
            work.align_and_commit_batch(
                "B", generate_kiln_hopper_stream(count=24, seed=2), "carb-v2", 8, verify_parity=False
            )
            _commit(work, "C", 3, count=24)
            work.retract_shard("B")

            _commit(reference, "A", 1, count=24)
            _commit(reference, "C", 3, count=24)
            _, rebuilt = work.ledger.load_checkpoint()
            _, expected = reference.ledger.load_checkpoint()
            self.assertEqual(rebuilt.recipe_version, "carb-v1")
            self.assertEqual(rebuilt.weights, expected.weights)
            self.assertEqual(rebuilt.bias, expected.bias)
        finally:
            work.close()
            reference.close()


class TestBatchContentConflict(unittest.TestCase):
    def test_identical_retry_is_idempotent_but_mutated_hopper_conflicts(self) -> None:
        pipeline = CathodeAlignmentPipeline(":memory:")
        try:
            original = generate_kiln_hopper_stream(count=24, seed=77)
            first = pipeline.align_and_commit_batch("DUP-1", original, "carb-v1", 8, verify_parity=False)
            self.assertFalse(first.receipt.duplicate)
            replay = pipeline.align_and_commit_batch(
                "DUP-1", generate_kiln_hopper_stream(count=24, seed=77), "carb-v1", 8, verify_parity=False
            )
            self.assertTrue(replay.receipt.duplicate)

            mutated = [r.to_dict() for r in original]
            changed = dict(mutated[0])
            changed["peak_temp_c"] = float(changed["peak_temp_c"]) + 25.0
            mutated[0] = changed
            changed_readings = [HopperReading.from_dict(row) for row in mutated]

            rev_before, state_before = pipeline.ledger.load_checkpoint()
            with self.assertRaises(BatchContentConflictError):
                pipeline.align_and_commit_batch(
                    "DUP-1", changed_readings, "carb-v1", 8, verify_parity=False
                )
            rev_after, state_after = pipeline.ledger.load_checkpoint()
            self.assertEqual(rev_before, rev_after)
            self.assertEqual(state_before.weights, state_after.weights)
            self.assertEqual(state_before.bias, state_after.bias)
            snap = pipeline.ledger_snapshot()
            self.assertEqual(snap.committed_batches, 1)
            self.assertEqual(snap.retracted_batches, 0)
        finally:
            pipeline.close()

    def test_ledger_rejects_conflicting_retry_without_writes(self) -> None:
        ledger = CathodeLedgerService(":memory:")
        try:
            first_pipeline = CathodeAlignmentPipeline(":memory:")
            second_pipeline = CathodeAlignmentPipeline(":memory:")
            try:
                r1 = first_pipeline.align_and_commit_batch(
                    "LED-1", generate_kiln_hopper_stream(count=16, seed=3),
                    "carb-v1", 8, verify_parity=False,
                )
                r2 = second_pipeline.align_and_commit_batch(
                    "LED-1", generate_kiln_hopper_stream(count=16, seed=99),
                    "carb-v1", 8, verify_parity=False,
                )
                acc1 = _booked_accumulator(first_pipeline, "LED-1")
                acc2 = _booked_accumulator(second_pipeline, "LED-1")
                cfg = OptimizerConfig(feature_dim=4)
            finally:
                first_pipeline.close()
                second_pipeline.close()

            st0 = OptimizerState.initial("carb-v1", 4)
            ledger.commit_batch("LED-1", "shard-x", st0, _state_of(r1),
                                r1.receipt.step_report, 0, acc1, cfg)
            # Same batch_id, different hopper-derived sufficient statistics -> 409-style error.
            with self.assertRaises(BatchContentConflictError):
                ledger.commit_batch(
                    "LED-1", "shard-x", st0, _state_of(r2), r2.receipt.step_report,
                    0, acc2, cfg,
                )
            rev, state = ledger.load_checkpoint()
            self.assertEqual(rev, 1)
            self.assertEqual(state.weights, _state_of(r1).weights)
        finally:
            ledger.close()


def _booked_accumulator(pipeline: CathodeAlignmentPipeline, batch_id: str) -> ShardAccumulator:
    row = pipeline.ledger._conn.execute(  # noqa: SLF001 - test-only introspection
        "SELECT accumulator_json FROM batch_commits WHERE batch_id = ?", (batch_id,)
    ).fetchone()
    return ShardAccumulator.from_snapshot_dict(json.loads(row["accumulator_json"]))


def _state_of(result) -> OptimizerState:
    report = result.receipt.step_report
    return OptimizerState(
        report.recipe_version, report.step_index, 0,
        report.weights_after, report.bias_after,
        ShardAccumulator.empty(4, "pending"), 0,
    )


class TestConcurrentReporting(unittest.TestCase):
    def test_concurrent_commits_keep_revisions_contiguous_and_replay_matches(self) -> None:
        pipeline = CathodeAlignmentPipeline(":memory:")
        errors: list[Exception] = []
        revisions: list[int] = []
        lock = threading.Lock()
        try:
            def worker(worker_id: int) -> None:
                try:
                    for k in range(5):
                        batch_id = f"crew-{worker_id}-{k}"
                        for _ in range(50):
                            rev, _ = pipeline.ledger.load_checkpoint()
                            try:
                                result = _commit(
                                    pipeline, batch_id, 900 + worker_id * 10 + k,
                                    count=16, span=8,
                                )
                                # Callers always pass the revision they based their step on.
                                self_local_rev = result.receipt.revision
                                with lock:
                                    revisions.append(self_local_rev)
                                break
                            except OptimisticLockError:
                                continue
                        else:  # pragma: no cover - exhaustion means a real regression
                            raise RuntimeError(f"could not commit {batch_id}")
                except Exception as exc:  # noqa: BLE001
                    with lock:
                        errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            self.assertEqual(errors, [])
            self.assertEqual(sorted(revisions), list(range(1, 41)))
            rev, checkpoint = pipeline.ledger.load_checkpoint()
            self.assertEqual(rev, 40)
            report = pipeline.recover_ledger()
            self.assertEqual(report.batches_replayed, 40)
            self.assertEqual(report.weights, checkpoint.weights)
            self.assertEqual(report.bias, checkpoint.bias)
            self.assertEqual(pipeline.ledger_snapshot().committed_batches, 40)
        finally:
            pipeline.close()


class TestRecoveryBudget(unittest.TestCase):
    def test_six_hundred_hopper_recovery_within_one_second_and_eight_megabytes(self) -> None:
        pipeline = CathodeAlignmentPipeline(":memory:")
        try:
            # 20 batches x 30 hoppers = 600 hopper observations, each batch persists moments.
            for batch_index in range(20):
                _commit(pipeline, f"bulk-{batch_index}", 500 + batch_index, count=30, span=10)
            report = pipeline.recover_ledger()
            self.assertEqual(report.batches_replayed, 20)
            self.assertLess(report.elapsed_ms, 1000.0)
            self.assertLess(report.peak_kb, 8.0 * 1024.0)

            # Retraction exercises the same replay path under the same budget.
            outcome = pipeline.retract_shard("bulk-7")
            self.assertTrue(outcome.retracted)
            second = pipeline.recover_ledger()
            self.assertEqual(second.batches_replayed, 19)
            self.assertLess(second.elapsed_ms, 1000.0)
            self.assertLess(second.peak_kb, 8.0 * 1024.0)
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
