"""SQLite WAL ledger persistence for recipes, idempotent commits, locks, and rollbacks."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from ..tap_optimizer.contracts import GradientStepReport, OptimizerState
from .contracts import (
    BatchCommitReceipt,
    CarbonRecipeRule,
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
    "report_json TEXT NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS retraction_log ("
    "retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL,"
    "reason TEXT NOT NULL, revision_after INTEGER NOT NULL, created_at TEXT NOT NULL);"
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


class CathodeLedgerService:
    """Transactional SQLite WAL ledger for cathode density alignment runs."""

    def __init__(self, db_path: str | Path = ":memory:", feature_dim: int = 4) -> None:
        self._db_path = str(db_path)
        self._feature_dim = feature_dim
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
        self._conn.close()

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    def register_recipe(self, rule: CarbonRecipeRule) -> CarbonRecipeRule:
        now = rule.created_at or _utc_now()
        with self._conn:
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
        row = self._conn.execute("SELECT revision, state_json FROM ledger_checkpoint WHERE id = 1").fetchone()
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
    ) -> BatchCommitReceipt:
        """Idempotently commit a gradient step with optimistic revision checking."""
        existing = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
        if existing is not None:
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
                raise OptimisticLockError(f"stale revision for {batch_id}: expected {expected_revision}, actual {current_rev}")

            next_rev = current_rev + 1
            before_json = json.dumps(state_before.to_snapshot_dict())
            after_json = json.dumps(state_after.to_snapshot_dict())
            report_json = json.dumps(report.to_dict())
            self._conn.execute(
                "INSERT INTO batch_commits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    batch_id, state_after.recipe_version, shard_id, "committed", report.key_digest,
                    report.active_samples, next_rev, before_json, after_json, report_json, now,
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

    def retract_batch(self, batch_id: str, reason: str = "late_hopper_correction") -> RetractionResult:
        """Retract a committed shard batch and roll checkpoint back to its pre-commit state."""
        row = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown batch_id: {batch_id}")
        if row["status"] == "retracted":
            rev, state = self.load_checkpoint()
            return RetractionResult(batch_id, False, True, rev, state.step_count, reason)

        now = _utc_now()
        restored = OptimizerState.from_snapshot_dict(json.loads(row["state_before_json"]))
        with self._conn:
            cur_row = self._conn.execute("SELECT revision FROM ledger_checkpoint WHERE id = 1").fetchone()
            assert cur_row is not None
            next_rev = int(cur_row["revision"]) + 1
            self._conn.execute("UPDATE batch_commits SET status='retracted' WHERE batch_id=?", (batch_id,))
            self._conn.execute(
                "UPDATE ledger_checkpoint SET revision=?, recipe_version=?, state_json=?, updated_at=? WHERE id=1",
                (next_rev, restored.recipe_version, json.dumps(restored.to_snapshot_dict()), now),
            )
            self._conn.execute(
                "INSERT INTO retraction_log (batch_id, reason, revision_after, created_at) VALUES (?, ?, ?, ?)",
                (batch_id, reason, next_rev, now),
            )
        return RetractionResult(batch_id, True, False, next_rev, restored.step_count, reason)

    def snapshot(self, limit: int = 20) -> LedgerSnapshot:
        """Return full checkpoint state and recent commit audit rows."""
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
        return LedgerSnapshot(rev, state.recipe_version, state, int(counts["c_cnt"] or 0), int(counts["r_cnt"] or 0), recent)
