"""SQLite WAL state store with optimistic calibration locking and rollback isolation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Sequence

from .contracts import (
    CalibrationVersionError, CommitConflictError, FlaggedAnnulusRecord,
    FluidCalibrationSnapshot, LensDecisionEntry, LensDecisionRecord, ReconcileSnapshot,
    RollbackReceipt, ScanCommitReceipt, SurfaceCheckpoint,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS fluid_calibrations (
    version INTEGER PRIMARY KEY, created_ts REAL NOT NULL, active INTEGER NOT NULL,
    rolled_back INTEGER NOT NULL DEFAULT 0, anchor_offsets_json TEXT NOT NULL,
    means_json TEXT NOT NULL, stds_json TEXT NOT NULL, variance_floor REAL NOT NULL,
    note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS surface_checkpoints (
    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, calibration_version INTEGER NOT NULL,
    step INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL,
    grad_norm REAL NOT NULL, effective_weight REAL NOT NULL, active INTEGER NOT NULL DEFAULT 1,
    created_ts REAL NOT NULL, batch_id TEXT NOT NULL,
    FOREIGN KEY(calibration_version) REFERENCES fluid_calibrations(version)
);
CREATE TABLE IF NOT EXISTS scan_commit_journal (
    commit_key TEXT PRIMARY KEY, batch_id TEXT NOT NULL UNIQUE, payload_hash TEXT NOT NULL,
    calibration_version INTEGER NOT NULL, checkpoint_id INTEGER NOT NULL,
    accepted_count INTEGER NOT NULL, masked_count INTEGER NOT NULL,
    cutoff_dropped INTEGER NOT NULL, created_ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS flagged_annuli (
    flag_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL,
    calibration_version INTEGER NOT NULL, lens_serial TEXT NOT NULL,
    annulus_zone TEXT NOT NULL, scan_ts REAL NOT NULL, action TEXT NOT NULL,
    severity REAL NOT NULL, reason TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS lens_hold_decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL,
    payload_hash TEXT NOT NULL, calibration_version INTEGER NOT NULL,
    checkpoint_step INTEGER NOT NULL, lens_serial TEXT NOT NULL,
    decision TEXT NOT NULL, release_scope TEXT NOT NULL,
    full_release_allowed INTEGER NOT NULL, model_update_blocked INTEGER NOT NULL,
    pre_rmse_nm REAL NOT NULL, post_rmse_nm REAL NOT NULL, max_pv_error_nm REAL NOT NULL,
    measured_zones_json TEXT NOT NULL, missing_zones_json TEXT NOT NULL,
    usable_zones_json TEXT NOT NULL, hold_reasons_json TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1, created_ts REAL NOT NULL,
    UNIQUE(batch_id, lens_serial)
);
CREATE INDEX IF NOT EXISTS idx_ckpt_active_ver ON surface_checkpoints(active, calibration_version, checkpoint_id);
CREATE INDEX IF NOT EXISTS idx_flagged_active_lens ON flagged_annuli(active, lens_serial, calibration_version);
CREATE INDEX IF NOT EXISTS idx_decisions_active_lens ON lens_hold_decisions(active, lens_serial, calibration_version);
"""


class PolishCheckpointStore:
    """Thread-safe SQLite WAL persistence for MRF calibration versions and checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, timeout=10.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
                self._conn.execute("PRAGMA synchronous = NORMAL")
            self._conn.executescript(_SCHEMA_SQL)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _to_cal(self, row: sqlite3.Row) -> FluidCalibrationSnapshot:
        return FluidCalibrationSnapshot(
            version=int(row["version"]), created_ts=float(row["created_ts"]),
            active=bool(row["active"]), rolled_back=bool(row["rolled_back"]),
            anchor_offsets=tuple(float(v) for v in json.loads(row["anchor_offsets_json"])),
            means=tuple(float(v) for v in json.loads(row["means_json"])),
            stds=tuple(float(v) for v in json.loads(row["stds_json"])),
            variance_floor=float(row["variance_floor"]), note=str(row["note"]),
        )

    def _to_ckpt(self, row: sqlite3.Row) -> SurfaceCheckpoint:
        return SurfaceCheckpoint(
            checkpoint_id=int(row["checkpoint_id"]), calibration_version=int(row["calibration_version"]),
            step=int(row["step"]), weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            bias=float(row["bias"]), grad_norm=float(row["grad_norm"]),
            effective_weight=float(row["effective_weight"]), active=bool(row["active"]),
            created_ts=float(row["created_ts"]), batch_id=str(row["batch_id"]),
        )

    def _to_receipt(self, row: sqlite3.Row, deduplicated: bool) -> ScanCommitReceipt:
        return ScanCommitReceipt(
            commit_key=str(row["commit_key"]), batch_id=str(row["batch_id"]),
            payload_hash=str(row["payload_hash"]), calibration_version=int(row["calibration_version"]),
            checkpoint_id=int(row["checkpoint_id"]), accepted_count=int(row["accepted_count"]),
            masked_count=int(row["masked_count"]), cutoff_dropped=int(row["cutoff_dropped"]),
            created_ts=float(row["created_ts"]), deduplicated=deduplicated,
        )

    def _to_decision(self, row: sqlite3.Row, deduplicated: bool = False) -> LensDecisionRecord:
        return LensDecisionRecord(
            decision_id=int(row["decision_id"]), batch_id=str(row["batch_id"]),
            payload_hash=str(row["payload_hash"]), lens_serial=str(row["lens_serial"]),
            calibration_version=int(row["calibration_version"]), checkpoint_step=int(row["checkpoint_step"]),
            decision=str(row["decision"]), release_scope=str(row["release_scope"]),
            full_release_allowed=bool(row["full_release_allowed"]),
            model_update_blocked=bool(row["model_update_blocked"]),
            pre_rmse_nm=float(row["pre_rmse_nm"]), post_rmse_nm=float(row["post_rmse_nm"]),
            max_pv_error_nm=float(row["max_pv_error_nm"]),
            measured_zones=tuple(str(z) for z in json.loads(row["measured_zones_json"])),
            missing_zones=tuple(str(z) for z in json.loads(row["missing_zones_json"])),
            usable_zones=tuple(str(z) for z in json.loads(row["usable_zones_json"])),
            hold_reasons=tuple(str(r) for r in json.loads(row["hold_reasons_json"])),
            active=bool(row["active"]), created_ts=float(row["created_ts"]), deduplicated=deduplicated,
        )

    def save_calibration(
        self, anchor_offsets: Sequence[float], means: Sequence[float], stds: Sequence[float],
        variance_floor: float = 1e-12, note: str = "", expected_version: int | None = None,
        created_ts: float | None = None,
    ) -> FluidCalibrationSnapshot:
        """Insert a new active calibration version with optional optimistic version check."""
        now_ts = float(created_ts if created_ts is not None else time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur_row = self._conn.execute("SELECT version FROM fluid_calibrations WHERE active = 1 ORDER BY version DESC LIMIT 1").fetchone()
                active_ver = int(cur_row["version"]) if cur_row is not None else 0
                if expected_version is not None and active_ver != expected_version:
                    raise CalibrationVersionError(f"expected active calibration version {expected_version}, found {active_ver}")
                next_ver = int(self._conn.execute("SELECT COALESCE(MAX(version), 0) AS m FROM fluid_calibrations").fetchone()["m"]) + 1
                self._conn.execute("UPDATE fluid_calibrations SET active = 0 WHERE active = 1")
                self._conn.execute(
                    "INSERT INTO fluid_calibrations VALUES (?, ?, 1, 0, ?, ?, ?, ?, ?)",
                    (next_ver, now_ts, json.dumps([float(v) for v in anchor_offsets]),
                     json.dumps([float(v) for v in means]), json.dumps([float(v) for v in stds]),
                     float(variance_floor), note),
                )
                row = self._conn.execute("SELECT * FROM fluid_calibrations WHERE version = ?", (next_ver,)).fetchone()
                self._conn.execute("COMMIT")
                return self._to_cal(row)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_active_calibration(self) -> FluidCalibrationSnapshot | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM fluid_calibrations WHERE active = 1 AND rolled_back = 0 ORDER BY version DESC LIMIT 1").fetchone()
            return self._to_cal(row) if row is not None else None

    def get_calibration(self, version: int) -> FluidCalibrationSnapshot:
        with self._lock:
            row = self._conn.execute("SELECT * FROM fluid_calibrations WHERE version = ?", (int(version),)).fetchone()
            if row is None:
                raise CalibrationVersionError(f"calibration version {version} does not exist")
            return self._to_cal(row)

    def list_calibrations(self) -> list[FluidCalibrationSnapshot]:
        with self._lock:
            return [self._to_cal(r) for r in self._conn.execute("SELECT * FROM fluid_calibrations ORDER BY version ASC").fetchall()]

    def get_latest_checkpoint(self, calibration_version: int | None = None) -> SurfaceCheckpoint | None:
        with self._lock:
            if calibration_version is None:
                active = self.get_active_calibration()
                if active is None:
                    return None
                calibration_version = active.version
            row = self._conn.execute(
                "SELECT * FROM surface_checkpoints WHERE active = 1 AND calibration_version = ? ORDER BY checkpoint_id DESC LIMIT 1",
                (int(calibration_version),),
            ).fetchone()
            return self._to_ckpt(row) if row is not None else None

    def get_checkpoint(self, checkpoint_id: int) -> SurfaceCheckpoint | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM surface_checkpoints WHERE checkpoint_id = ?", (int(checkpoint_id),)).fetchone()
            return self._to_ckpt(row) if row is not None else None

    def find_commit_by_batch_id(self, batch_id: str) -> ScanCommitReceipt | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM scan_commit_journal WHERE batch_id = ?", (batch_id,)).fetchone()
            return self._to_receipt(row, deduplicated=True) if row is not None else None

    def commit_surface_update(
        self, *, batch_id: str, payload_hash: str, calibration_version: int, step: int,
        weights: Sequence[float], bias: float, grad_norm: float, effective_weight: float,
        accepted_count: int, masked_count: int, cutoff_dropped: int,
        expected_version: int | None = None, created_ts: float | None = None,
    ) -> tuple[SurfaceCheckpoint, ScanCommitReceipt]:
        """Atomically persist a new model checkpoint and idempotent commit journal entry."""
        now_ts = float(created_ts if created_ts is not None else time.time())
        commit_key = hashlib.sha256(f"{batch_id}:{payload_hash}".encode("utf-8")).hexdigest()[:32]
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM scan_commit_journal WHERE batch_id = ?", (batch_id,)).fetchone()
                if existing is not None:
                    if str(existing["payload_hash"]) != payload_hash:
                        raise CommitConflictError(f"batch_id '{batch_id}' already committed with a different payload digest")
                    ckpt_row = self._conn.execute("SELECT * FROM surface_checkpoints WHERE checkpoint_id = ?", (int(existing["checkpoint_id"]),)).fetchone()
                    self._conn.execute("COMMIT")
                    return self._to_ckpt(ckpt_row), self._to_receipt(existing, deduplicated=True)

                active_row = self._conn.execute("SELECT version FROM fluid_calibrations WHERE active = 1 AND rolled_back = 0 LIMIT 1").fetchone()
                if active_row is None:
                    raise CalibrationVersionError("no active fluid calibration found")
                active_ver = int(active_row["version"])
                if active_ver != int(calibration_version):
                    raise CalibrationVersionError(f"commit pinned to version {calibration_version}, active is {active_ver}")
                if expected_version is not None and active_ver != int(expected_version):
                    raise CalibrationVersionError(f"optimistic lock mismatch: expected {expected_version}, active {active_ver}")

                cur = self._conn.execute(
                    "INSERT INTO surface_checkpoints (calibration_version, step, weights_json, bias, grad_norm, effective_weight, active, created_ts, batch_id) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)",
                    (active_ver, int(step), json.dumps([float(w) for w in weights]), float(bias),
                     float(grad_norm), float(effective_weight), now_ts, batch_id),
                )
                ckpt_id = int(cur.lastrowid)
                self._conn.execute(
                    "INSERT INTO scan_commit_journal VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (commit_key, batch_id, payload_hash, active_ver, ckpt_id,
                     int(accepted_count), int(masked_count), int(cutoff_dropped), now_ts),
                )
                ckpt_row = self._conn.execute("SELECT * FROM surface_checkpoints WHERE checkpoint_id = ?", (ckpt_id,)).fetchone()
                j_row = self._conn.execute("SELECT * FROM scan_commit_journal WHERE commit_key = ?", (commit_key,)).fetchone()
                self._conn.execute("COMMIT")
                return self._to_ckpt(ckpt_row), self._to_receipt(j_row, deduplicated=False)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_flagged_annuli(
        self, *, batch_id: str, calibration_version: int,
        entries: Sequence[tuple[str, str, float, str, float, str]],
    ) -> list[FlaggedAnnulusRecord]:
        """Persist quarantined or down-weighted annulus decisions under the active version."""
        if not entries:
            return []
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                inserted: list[FlaggedAnnulusRecord] = []
                for lens_serial, annulus_zone, scan_ts, action, severity, reason in entries:
                    cur = self._conn.execute(
                        "INSERT INTO flagged_annuli (batch_id, calibration_version, lens_serial, annulus_zone, scan_ts, action, severity, reason, active) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)",
                        (batch_id, int(calibration_version), lens_serial, annulus_zone, float(scan_ts), action, float(severity), reason),
                    )
                    inserted.append(FlaggedAnnulusRecord(int(cur.lastrowid), batch_id, int(calibration_version), lens_serial, annulus_zone, float(scan_ts), action, float(severity), reason, True))
                self._conn.execute("COMMIT")
                return inserted
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_flagged_annuli(self, *, lens_serial: str | None = None, active_only: bool = True) -> list[FlaggedAnnulusRecord]:
        with self._lock:
            clauses, params = [], []
            if active_only:
                clauses.append("active = 1")
            if lens_serial is not None:
                clauses.append("lens_serial = ?")
                params.append(lens_serial)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = self._conn.execute(f"SELECT * FROM flagged_annuli {where} ORDER BY flag_id ASC", params).fetchall()
            return [
                FlaggedAnnulusRecord(int(r["flag_id"]), str(r["batch_id"]), int(r["calibration_version"]), str(r["lens_serial"]),
                                     str(r["annulus_zone"]), float(r["scan_ts"]), str(r["action"]), float(r["severity"]), str(r["reason"]), bool(r["active"]))
                for r in rows
            ]

    def record_lens_decisions(
        self, *, batch_id: str, payload_hash: str, entries: Sequence[LensDecisionEntry],
        created_ts: float | None = None,
    ) -> list[LensDecisionRecord]:
        """Persist one batch of lens reconcile verdicts idempotently under UNIQUE(batch_id, lens_serial)."""
        now_ts = float(created_ts if created_ts is not None else time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM lens_hold_decisions WHERE batch_id = ? ORDER BY lens_serial ASC", (batch_id,),
                ).fetchall()
                if existing:
                    for row in existing:
                        if str(row["payload_hash"]) != payload_hash:
                            raise CommitConflictError(
                                f"batch_id '{batch_id}' already adjudicated with a different payload digest"
                            )
                    self._conn.execute("COMMIT")
                    return [self._to_decision(r, deduplicated=True) for r in existing]
                for entry in entries:
                    self._conn.execute(
                        "INSERT INTO lens_hold_decisions (batch_id, payload_hash, calibration_version, checkpoint_step, lens_serial, "
                        "decision, release_scope, full_release_allowed, model_update_blocked, pre_rmse_nm, post_rmse_nm, max_pv_error_nm, "
                        "measured_zones_json, missing_zones_json, usable_zones_json, hold_reasons_json, active, created_ts) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
                        (
                            batch_id, payload_hash, int(entry.calibration_version), int(entry.checkpoint_step), entry.lens_serial,
                            entry.decision, entry.release_scope, int(entry.full_release_allowed), int(entry.model_update_blocked),
                            float(entry.pre_rmse_nm), float(entry.post_rmse_nm), float(entry.max_pv_error_nm),
                            json.dumps([str(z) for z in entry.measured_zones]), json.dumps([str(z) for z in entry.missing_zones]),
                            json.dumps([str(z) for z in entry.usable_zones]), json.dumps([str(r) for r in entry.hold_reasons]), now_ts,
                        ),
                    )
                rows = self._conn.execute(
                    "SELECT * FROM lens_hold_decisions WHERE batch_id = ? ORDER BY lens_serial ASC", (batch_id,),
                ).fetchall()
                self._conn.execute("COMMIT")
                return [self._to_decision(r, deduplicated=False) for r in rows]
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def find_decisions_by_batch_id(self, batch_id: str, *, active_only: bool = False) -> list[LensDecisionRecord]:
        with self._lock:
            where = "WHERE batch_id = ?" + (" AND active = 1" if active_only else "")
            rows = self._conn.execute(
                f"SELECT * FROM lens_hold_decisions {where} ORDER BY lens_serial ASC", (batch_id,),
            ).fetchall()
            return [self._to_decision(r) for r in rows]

    def list_lens_decisions(self, *, lens_serial: str | None = None, active_only: bool = True) -> list[LensDecisionRecord]:
        with self._lock:
            clauses, params = [], []
            if active_only:
                clauses.append("active = 1")
            if lens_serial is not None:
                clauses.append("lens_serial = ?")
                params.append(lens_serial)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = self._conn.execute(f"SELECT * FROM lens_hold_decisions {where} ORDER BY decision_id ASC", params).fetchall()
            return [self._to_decision(r) for r in rows]

    def read_reconcile_snapshot(self, *, lens_serial: str | None = None, active_only: bool = True) -> ReconcileSnapshot:
        """Atomically read active calibration, its latest checkpoint, flags, and lens decisions."""
        with self._lock:
            active_cal = self.get_active_calibration()
            latest_ckpt = self.get_latest_checkpoint(active_cal.version) if active_cal is not None else None
            flags = self.list_flagged_annuli(lens_serial=lens_serial, active_only=active_only)
            decisions = self.list_lens_decisions(lens_serial=lens_serial, active_only=active_only)
            return ReconcileSnapshot(active_cal, latest_ckpt, tuple(flags), tuple(decisions))

    def rollback_to_version(self, target_version: int, reason: str = "calibration_rollback") -> RollbackReceipt:
        """Atomically reactivate an earlier calibration and isolate newer dirty state."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if self._conn.execute("SELECT 1 FROM fluid_calibrations WHERE version = ?", (int(target_version),)).fetchone() is None:
                    raise CalibrationVersionError(f"cannot rollback: version {target_version} not found")
                prev_row = self._conn.execute("SELECT version FROM fluid_calibrations WHERE active = 1 ORDER BY version DESC LIMIT 1").fetchone()
                prev_ver = int(prev_row["version"]) if prev_row is not None else 0
                cur_cal = self._conn.execute("UPDATE fluid_calibrations SET active = 0, rolled_back = 1 WHERE version > ?", (int(target_version),))
                self._conn.execute("UPDATE fluid_calibrations SET active = 0 WHERE version < ?", (int(target_version),))
                self._conn.execute("UPDATE fluid_calibrations SET active = 1, rolled_back = 0 WHERE version = ?", (int(target_version),))
                cur_ckpt = self._conn.execute("UPDATE surface_checkpoints SET active = 0 WHERE calibration_version > ? AND active = 1", (int(target_version),))
                cur_flags = self._conn.execute("UPDATE flagged_annuli SET active = 0 WHERE calibration_version > ? AND active = 1", (int(target_version),))
                cur_decisions = self._conn.execute("UPDATE lens_hold_decisions SET active = 0 WHERE calibration_version > ? AND active = 1", (int(target_version),))
                restored = self._conn.execute("SELECT checkpoint_id FROM surface_checkpoints WHERE calibration_version = ? AND active = 1 ORDER BY checkpoint_id DESC LIMIT 1", (int(target_version),)).fetchone()
                self._conn.execute("COMMIT")
                return RollbackReceipt(
                    int(target_version), prev_ver, int(cur_cal.rowcount), int(cur_ckpt.rowcount),
                    int(cur_flags.rowcount), int(restored["checkpoint_id"]) if restored else None, reason,
                    int(cur_decisions.rowcount),
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
