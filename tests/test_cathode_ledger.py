"""Unit tests for cathode_ledger SQLite WAL persistence, idempotency, locking, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from lfp_tap_accum.cathode_ledger import (
    CarbonRecipeRule,
    CathodeLedgerService,
    OptimisticLockError,
)
from lfp_tap_accum.tap_optimizer import GradientStepReport, OptimizerState


def _make_step_pair(
    recipe_version: str = "carb-v1",
    step_before: int = 0,
    bias_after: float = 1.28,
) -> tuple[OptimizerState, OptimizerState, GradientStepReport]:
    st_before = OptimizerState.initial(recipe_version=recipe_version, feature_dim=4, initial_bias=1.25)
    if step_before > 0:
        st_before = OptimizerState(
            recipe_version=recipe_version,
            step_count=step_before,
            version_reset_count=0,
            weights=(0.01, -0.01, 0.0, 0.02),
            bias=1.26,
            pending_accumulator=st_before.pending_accumulator,
            pending_micro_batches=0,
        )
    st_after = OptimizerState(
        recipe_version=recipe_version,
        step_count=step_before + 1,
        version_reset_count=0,
        weights=(0.03, -0.02, 0.01, 0.04),
        bias=bias_after,
        pending_accumulator=st_before.pending_accumulator,
        pending_micro_batches=0,
    )
    report = GradientStepReport(
        recipe_version=recipe_version,
        step_index=step_before + 1,
        micro_batches_merged=2,
        active_samples=16,
        weight_sum=16.0,
        loss_before=0.05,
        loss_after=0.03,
        raw_grad_norm=0.4,
        clipped_grad_norm=0.4,
        was_clipped=False,
        grad_weights=(-0.1, 0.05, -0.02, -0.08),
        grad_bias=-0.03,
        weights_after=st_after.weights,
        bias_after=st_after.bias,
        key_digest="digest-abc-123",
    )
    return st_before, st_after, report


class TestCathodeLedger(unittest.TestCase):
    def test_wal_mode_enabled_for_disk_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ledger.sqlite3"
            ledger = CathodeLedgerService(db_path=db_path)
            try:
                self.assertEqual(ledger.journal_mode(), "wal")
                rev, state = ledger.load_checkpoint()
                self.assertEqual(rev, 0)
                self.assertEqual(state.recipe_version, "carb-v1")
            finally:
                ledger.close()

    def test_idempotent_batch_commit_returns_duplicate_receipt_without_double_apply(self) -> None:
        ledger = CathodeLedgerService(db_path=":memory:")
        try:
            st0, st1, rep = _make_step_pair()
            first = ledger.commit_batch("B-001", "RCK-01", st0, st1, rep, expected_revision=0)
            second = ledger.commit_batch("B-001", "RCK-01", st0, st1, rep, expected_revision=0)

            self.assertFalse(first.duplicate)
            self.assertTrue(second.duplicate)
            self.assertEqual(first.revision, 1)
            self.assertEqual(second.revision, 1)
            rev, cur = ledger.load_checkpoint()
            self.assertEqual(rev, 1)
            self.assertEqual(cur.step_count, 1)
        finally:
            ledger.close()

    def test_optimistic_lock_rejects_stale_expected_revision(self) -> None:
        ledger = CathodeLedgerService(db_path=":memory:")
        try:
            st0, st1, rep1 = _make_step_pair()
            ledger.commit_batch("B-001", "RCK-01", st0, st1, rep1, expected_revision=0)
            _, st2, rep2 = _make_step_pair(step_before=1, bias_after=1.31)
            with self.assertRaises(OptimisticLockError):
                ledger.commit_batch("B-002", "RCK-02", st1, st2, rep2, expected_revision=0)
            rev, _ = ledger.load_checkpoint()
            self.assertEqual(rev, 1)
        finally:
            ledger.close()

    def test_retract_batch_rolls_back_checkpoint_and_is_idempotent(self) -> None:
        ledger = CathodeLedgerService(db_path=":memory:")
        try:
            st0, st1, rep = _make_step_pair()
            ledger.commit_batch("B-LATE", "RCK-03", st0, st1, rep, expected_revision=0)

            ret1 = ledger.retract_batch("B-LATE", reason="late_hopper_moisture_alarm")
            self.assertTrue(ret1.retracted)
            self.assertFalse(ret1.already_retracted)
            self.assertEqual(ret1.restored_step_count, 0)
            self.assertEqual(ret1.new_revision, 2)

            rev, restored = ledger.load_checkpoint()
            self.assertEqual(rev, 2)
            self.assertEqual(restored.bias, st0.bias)

            ret2 = ledger.retract_batch("B-LATE", reason="duplicate_retract")
            self.assertFalse(ret2.retracted)
            self.assertTrue(ret2.already_retracted)
        finally:
            ledger.close()

    def test_retract_unknown_batch_raises_key_error(self) -> None:
        ledger = CathodeLedgerService(db_path=":memory:")
        try:
            with self.assertRaises(KeyError):
                ledger.retract_batch("NON-EXISTENT")
        finally:
            ledger.close()

    def test_register_and_list_carbon_recipes(self) -> None:
        ledger = CathodeLedgerService(db_path=":memory:")
        try:
            ledger.register_recipe(
                CarbonRecipeRule("carb-v2", 0.025, 0.02, 3.0, "high compaction recipe")
            )
            fetched = ledger.get_recipe("carb-v2")
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertAlmostEqual(fetched.learning_rate, 0.025)
            names = [r.recipe_version for r in ledger.list_recipes()]
            self.assertEqual(names, ["carb-v1", "carb-v2"])
        finally:
            ledger.close()

    def test_snapshot_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "reopen.sqlite3"
            ledger1 = CathodeLedgerService(db_path=db_path)
            st0, st1, rep = _make_step_pair()
            ledger1.commit_batch("B-PERSIST", "RCK-01", st0, st1, rep, expected_revision=0)
            ledger1.close()

            ledger2 = CathodeLedgerService(db_path=db_path)
            try:
                snap = ledger2.snapshot()
                self.assertEqual(snap.revision, 1)
                self.assertEqual(snap.committed_batches, 1)
                self.assertEqual(snap.retracted_batches, 0)
                self.assertEqual(snap.recent_receipts[0]["batch_id"], "B-PERSIST")
            finally:
                ledger2.close()


if __name__ == "__main__":
    unittest.main()
