"""SQLite WAL ledger persistence for recipes, idempotent commits, locks, and replay-based rollbacks.

Retraction semantics
--------------------
A retraction must leave the checkpoint exactly as if the retracted batch had never been
booked, while every other booked batch still contributes.  Because gradient steps are not
invertible in general, retraction is implemented as an *exact replay*: each booked batch
persists its anchored sufficient statistics (``ShardAccumulator``) together with the
optimizer hyper-parameters in force at commit time.  After a batch is flagged ``retracted``
the checkpoint is rebuilt from genesis by re-applying every still-committed batch in the
original booking order.  Repeated and out-of-order retractions therefore converge on the
same state as training on the surviving batches alone.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
import tracemalloc
from typing import Any

from ..rotary_combine.contracts import ShardAccumulator
from ..tap_optimizer.contracts import GradientStepReport, OptimizerConfig, OptimizerState
from ..tap_optimizer.service import TapOptimizerService
from .contracts import (
    BatchCommitReceipt,
    BatchContentConflictError,
    CarbonRecipeRule,
    LedgerRecoveryReport,
    LedgerSnapshot,
    OptimisticLockError,
    RetractionResult,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS carbon_recipes ("
    "recipe_version TEXT PRIMARY KEY, learning_rate REAL NOT NULL, ridge_alpha REAL NOT NULL,"
    "max_grad_norm REAL NOT NULL, notes TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS ledger_checkpoint ("
    "id INTEGER PRIMARY KEY CHECK (id = 1), revision INTEGER NOT NULL,"
    "recipe_version TEXT NOT NULL, state_json TEXT NOT NULL, updated_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_commits ("
    "batch_id TEXT PRIMARY KEY, recipe_version TEXT NOT NULL, shard_id TEXT NOT NULL,"
    "status TEXT NOT NULL, key_digest TEXT NOT NULL, active_samples INTEGER NOT NULL,"
    "revision INTEGER NOT NULL, state_before_json TEXT NOT NULL, state_after_json TEXT NOT NULL,"
    "report_json TEXT NOT NULL, created_at TEXT NOT NULL,"
    "accumulator_json TEXT NOT NULL DEFAULT '', optimizer_config_json TEXT NOT NULL DEFAULT '',"
    "content_digest TEXT NOT NULL DEFAULT '');"
    "CREATE TABLE IF NOT EXISTS retraction_log ("
    "retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL,"
    "reason TEXT NOT NULL, revision_after INTEGER NOT NULL, created_at TEXT NOT NULL);"
)

# Columns added after the initial schema release; migrated onto pre-existing databases.
_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("accumulator_json", "TEXT NOT NULL DEFAULT ''"),
    ("optimizer_config_json", "TEXT NOT NULL DEFAULT ''"),
    ("content_digest", "TEXT NOT NULL DEFAULT ''"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _report_from_json(raw: str) -> GradientStepReport:
    d = json.loads(raw)
    return GradientStepReport(
        str(d["recipe_version"]), int(d["step_index"]), int(d["micro_batches_merged"]),
        int(d["active_samples"]), float(d["weight_sum"]), float(d["loss_before"]),
        float(d["loss_after"]), float(d["raw_grad_norm"]), float(d["clipped_grad_norm"]),
        bool(d["was_clipped"]), tuple(float(v) for v in d["grad_weights"]), float(d["grad_bias"]),
        tuple(float(v) for v in d["weights_after"]), float(d["bias_after"]), str(d["key_digest"]),
    )


def _row_to_recipe(row: sqlite3.Row) -> CarbonRecipeRule:
    return CarbonRecipeRule(
        row["recipe_version"], float(row["learning_rate"]), float(row["ridge_alpha"]),
        float(row["max_grad_norm"]), row["notes"], row["created_at"],
    )


def _batch_content_digest(recipe_version: str, shard_id: str, accumulator: ShardAccumulator) -> str:
    """Fingerprint the exact hopper-derived payload carried by a batch attempt.

    The accumulator snapshot embeds the Decimal sufficient moments, sample count and the
    canonical multiset key digest, so swapping any hopper reading (even one that keeps the
    same canonical keys) changes the digest.
    """
    payload = json.dumps(
        {
            "recipe_version": recipe_version,
            "shard_id": shard_id,
            "accumulator": accumulator.to_snapshot_dict(),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CathodeLedgerService:
    """Transactional SQLite WAL ledger for cathode density alignment runs."""

    def __init__(self, db_path: str | Path = ":memory:", feature_dim: int = 4) -> None:
        self._db_path = str(db_path)
        self._feature_dim = feature_dim
        # Serializes check-then-write critical sections across concurrent reporting threads.
        # SQLite alone only serializes individual statements, not the read-modify-write
        # sequences that guard revisions, idempotency keys and retraction replays.
        self._method_lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(SCHEMA_SQL)
        existing_cols = {
            row["name"] for row in self._conn.execute("PRAGMA table_info(batch_commits)").fetchall()
        }
        for column, declaration in _MIGRATION_COLUMNS:
            if column not in existing_cols:
                self._conn.execute(
                    f"ALTER TABLE batch_commits ADD COLUMN {column} {declaration}"
                )
        if self._conn.execute("SELECT id FROM ledger_checkpoint WHERE id = 1").fetchone() is None:
            now = _utc_now()
            init_state = OptimizerState.initial("carb-v1", self._feature_dim)
            self._conn.execute(
                "INSERT OR IGNORE INTO carbon_recipes VALUES (?, ?, ?, ?, ?, ?)",
                ("carb-v1", 0.04, 0.015, 4.0, "default carbonization rule", now),
            )
            self._conn.execute(
                "INSERT INTO ledger_checkpoint VALUES (1, 0, ?, ?, ?)",
                ("carb-v1", json.dumps(init_state.to_snapshot_dict()), now),
            )
        self._conn.commit()

    def close(self) -> None:
        with self._method_lock:
            self._conn.close()

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    def register_recipe(self, rule: CarbonRecipeRule) -> CarbonRecipeRule:
        now = rule.created_at or _utc_now()
        with self._method_lock, self._conn:
            self._conn.execute(
                "INSERT INTO carbon_recipes VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(recipe_version) DO UPDATE SET learning_rate=excluded.learning_rate, "
                "ridge_alpha=excluded.ridge_alpha, max_grad_norm=excluded.max_grad_norm, notes=excluded.notes",
                (rule.recipe_version, rule.learning_rate, rule.ridge_alpha, rule.max_grad_norm, rule.notes, now),
            )
        return CarbonRecipeRule(rule.recipe_version, rule.learning_rate, rule.ridge_alpha, rule.max_grad_norm, rule.notes, now)

    def get_recipe(self, recipe_version: str) -> CarbonRecipeRule | None:
        row = self._conn.execute("SELECT * FROM carbon_recipes WHERE recipe_version = ?", (recipe_version,)).fetchone()
        return _row_to_recipe(row) if row is not None else None

    def list_recipes(self) -> list[CarbonRecipeRule]:
        rows = self._conn.execute("SELECT * FROM carbon_recipes ORDER BY recipe_version ASC").fetchall()
        return [_row_to_recipe(r) for r in rows]

    def load_checkpoint(self) -> tuple[int, OptimizerState]:
        with self._method_lock:
            row = self._conn.execute(
                "SELECT revision, state_json FROM ledger_checkpoint WHERE id = 1"
            ).fetchone()
            assert row is not None
            return int(row["revision"]), OptimizerState.from_snapshot_dict(json.loads(row["state_json"]))

    def commit_batch(
        self,
        batch_id: str,
        shard_id: str,
        state_before: OptimizerState,
        state_after: OptimizerState,
        report: GradientStepReport,
        expected_revision: int | None = None,
        accumulator: ShardAccumulator | None = None,
        optimizer_config: OptimizerConfig | None = None,
    ) -> BatchCommitReceipt:
        """Idempotently commit a gradient step with optimistic revision checking.

        A retried ``batch_id`` is only accepted as an idempotent replay when its hopper
        payload still matches the booked receipt (same content digest, recipe and shard).
        A retry carrying different hopper data raises :class:`BatchContentConflictError`
        and never mutates the ledger.
        """
        acc = accumulator or ShardAccumulator.empty(self._feature_dim, shard_id)
        cfg = optimizer_config or OptimizerConfig(feature_dim=self._feature_dim)
        incoming_digest = _batch_content_digest(state_after.recipe_version, shard_id, acc)

        with self._method_lock:
            existing = self._conn.execute(
                "SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            if existing is not None:
                self._assert_same_payload(existing, state_after.recipe_version, shard_id, report, incoming_digest)
                return BatchCommitReceipt(
                    existing["batch_id"], existing["recipe_version"], existing["shard_id"], existing["status"],
                    True, int(existing["revision"]), int(existing["active_samples"]),
                    existing["key_digest"], _report_from_json(existing["report_json"]), existing["created_at"],
                )

            now = _utc_now()
            with self._conn:
                cur_row = self._conn.execute("SELECT revision FROM ledger_checkpoint WHERE id = 1").fetchone()
                assert cur_row is not None
                current_rev = int(cur_row["revision"])
                if expected_revision is not None and expected_revision != current_rev:
                    raise OptimisticLockError(
                        f"stale revision for {batch_id}: expected {expected_revision}, actual {current_rev}"
                    )

                next_rev = current_rev + 1
                before_json = json.dumps(state_before.to_snapshot_dict())
                after_json = json.dumps(state_after.to_snapshot_dict())
                report_json = json.dumps(report.to_dict())
                self._conn.execute(
                    "INSERT INTO batch_commits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        batch_id, state_after.recipe_version, shard_id, "committed", report.key_digest,
                        report.active_samples, next_rev, before_json, after_json, report_json, now,
                        json.dumps(acc.to_snapshot_dict()), json.dumps(cfg.to_dict()), incoming_digest,
                    ),
                )
                self._conn.execute(
                    "UPDATE ledger_checkpoint SET revision=?, recipe_version=?, state_json=?, updated_at=? WHERE id=1",
                    (next_rev, state_after.recipe_version, after_json, now),
                )

            return BatchCommitReceipt(
                batch_id, state_after.recipe_version, shard_id, "committed",
                False, next_rev, report.active_samples, report.key_digest, report, now,
            )

    def _assert_same_payload(
        self,
        existing: sqlite3.Row,
        recipe_version: str,
        shard_id: str,
        report: GradientStepReport,
        incoming_digest: str,
    ) -> None:
        """Raise BatchContentConflictError without any write when a retry diverges."""
        mismatches: list[str] = []
        if existing["recipe_version"] != recipe_version:
            mismatches.append(f"recipe_version booked={existing['recipe_version']} retry={recipe_version}")
        if existing["shard_id"] != shard_id:
            mismatches.append(f"shard_id booked={existing['shard_id']} retry={shard_id}")
        if existing["key_digest"] != report.key_digest:
            mismatches.append("key_digest differs")
        stored_digest = existing["content_digest"]
        if stored_digest and incoming_digest and stored_digest != incoming_digest:
            mismatches.append("hopper content digest differs")
        if mismatches:
            raise BatchContentConflictError(
                f"batch_id {existing['batch_id']} was already booked with different hopper data: "
                + "; ".join(mismatches)
            )

    def _replay_committed_batches(self) -> tuple[OptimizerState, int, int]:
        """Rebuild optimizer state by replaying all booked (non-retracted) batches.

        The replay starts from the same genesis state the ledger was initialized with and
        applies each surviving batch's stored sufficient statistics with the optimizer
        hyper-parameters captured at its original commit time, in booking (revision) order.
        """
        rows = self._conn.execute(
            "SELECT * FROM batch_commits WHERE status = 'committed' ORDER BY revision ASC"
        ).fetchall()
        state = OptimizerState.initial("carb-v1", self._feature_dim)
        replayed = 0
        skipped_empty = 0
        for row in rows:
            recipe_version = str(row["recipe_version"])
            if recipe_version != state.recipe_version:
                # Mirror pipeline.align_and_commit_batch: switching recipes clears pending state.
                state = TapOptimizerService(OptimizerConfig(feature_dim=self._feature_dim)).switch_recipe_version(
                    state, recipe_version
                )
            cfg = self._config_from_row(row)
            opt = TapOptimizerService(cfg)
            raw_acc = row["accumulator_json"]
            if raw_acc:
                acc = ShardAccumulator.from_snapshot_dict(json.loads(raw_acc))
                if not acc.is_empty:
                    state = opt.accumulate_shard(state, acc, recipe_version)
                else:
                    skipped_empty += 1
            else:
                skipped_empty += 1
            state, _ = opt.apply_accumulated_step(state)
            replayed += 1
        return state, replayed, skipped_empty

    def _config_from_row(self, row: sqlite3.Row) -> OptimizerConfig:
        raw_cfg = row["optimizer_config_json"]
        if not raw_cfg:
            return OptimizerConfig(feature_dim=self._feature_dim)
        payload = json.loads(raw_cfg)
        return OptimizerConfig(
            feature_dim=int(payload.get("feature_dim", self._feature_dim)),
            learning_rate=float(payload["learning_rate"]),
            ridge_alpha=float(payload["ridge_alpha"]),
            max_grad_norm=float(payload["max_grad_norm"]),
            strict_version_lock=bool(payload.get("strict_version_lock", True)),
        )

    def retract_batch(self, batch_id: str, reason: str = "late_hopper_correction") -> RetractionResult:
        """Retract a booked batch and rebuild the checkpoint from the surviving batches.

        The resulting weights are bit-for-bit equivalent to training on the remaining
        committed batches only, regardless of where the retracted batch sat in the chain
        or how many other batches were retracted beforehand.
        """
        with self._method_lock:
            row = self._conn.execute(
                "SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown batch_id: {batch_id}")
            if row["status"] == "retracted":
                rev, state = self.load_checkpoint()
                return RetractionResult(batch_id, False, True, rev, state.step_count, reason)

            now = _utc_now()
            with self._conn:
                cur_row = self._conn.execute(
                    "SELECT revision FROM ledger_checkpoint WHERE id = 1"
                ).fetchone()
                assert cur_row is not None
                next_rev = int(cur_row["revision"]) + 1
                self._conn.execute(
                    "UPDATE batch_commits SET status='retracted' WHERE batch_id=?", (batch_id,)
                )
                restored, _, _ = self._replay_committed_batches()
                self._conn.execute(
                    "UPDATE ledger_checkpoint SET revision=?, recipe_version=?, state_json=?, updated_at=? WHERE id=1",
                    (next_rev, restored.recipe_version, json.dumps(restored.to_snapshot_dict()), now),
                )
                self._conn.execute(
                    "INSERT INTO retraction_log (batch_id, reason, revision_after, created_at) VALUES (?, ?, ?, ?)",
                    (batch_id, reason, next_rev, now),
                )
            return RetractionResult(batch_id, True, False, next_rev, restored.step_count, reason)

    def recover_checkpoint(self, persist: bool = False) -> LedgerRecoveryReport:
        """Rebuild the checkpoint from surviving batches and report time/memory telemetry.

        Used for shift-handover recovery and for performance gating.  With ``persist=False``
        the ledger is untouched and the report merely describes the rebuilt state; with
        ``persist=True`` a new revision is written atomically.
        """
        with self._method_lock:
            retracted_rows = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM batch_commits WHERE status = 'retracted'"
                ).fetchone()[0]
            )
            tracing_owned = not tracemalloc.is_tracing()
            if tracing_owned:
                tracemalloc.start()
            t0 = time.perf_counter()
            state, replayed, _skipped_empty = self._replay_committed_batches()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            if tracing_owned:
                tracemalloc.stop()

            revision = int(
                self._conn.execute("SELECT revision FROM ledger_checkpoint WHERE id = 1").fetchone()[0]
            )
            if persist:
                now = _utc_now()
                with self._conn:
                    cur_row = self._conn.execute(
                        "SELECT revision FROM ledger_checkpoint WHERE id = 1"
                    ).fetchone()
                    revision = int(cur_row["revision"]) + 1
                    self._conn.execute(
                        "UPDATE ledger_checkpoint SET revision=?, recipe_version=?, state_json=?, updated_at=? WHERE id=1",
                        (revision, state.recipe_version, json.dumps(state.to_snapshot_dict()), now),
                    )
            return LedgerRecoveryReport(
                batches_replayed=replayed,
                batches_skipped_retracted=retracted_rows,
                recovered_revision=revision,
                recovered_step_count=state.step_count,
                weights=state.weights,
                bias=state.bias,
                elapsed_ms=elapsed_ms,
                peak_kb=peak_bytes / 1024.0,
            )

    def snapshot(self, limit: int = 20) -> LedgerSnapshot:
        """Return full checkpoint state and recent commit audit rows."""
        with self._method_lock:
            rev, state = self.load_checkpoint()
            counts = self._conn.execute(
                "SELECT SUM(CASE WHEN status='committed' THEN 1 ELSE 0 END) AS c_cnt, "
                "SUM(CASE WHEN status='retracted' THEN 1 ELSE 0 END) AS r_cnt FROM batch_commits"
            ).fetchone()
            rows = self._conn.execute(
                "SELECT batch_id, recipe_version, shard_id, status, key_digest, active_samples, revision, created_at "
                "FROM batch_commits ORDER BY revision DESC LIMIT ?",
                (limit,),
            ).fetchall()
            recent: tuple[dict[str, Any], ...] = tuple(dict(r) for r in rows)
            return LedgerSnapshot(
                rev, state.recipe_version, state,
                int(counts["c_cnt"] or 0), int(counts["r_cnt"] or 0), recent,
            )
