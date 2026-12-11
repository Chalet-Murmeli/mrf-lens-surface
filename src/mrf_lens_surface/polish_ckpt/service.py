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
    FluidCalibrationSnapshot, RollbackReceipt, ScanCommitReceipt, SurfaceCheckpoint,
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
CREATE INDEX IF NOT EXISTS idx_ckpt_active_ver ON surface_checkpoints(active, calibration_version, checkpoint_id);
CREATE INDEX IF NOT EXISTS idx_flagged_active_lens ON flagged_annuli(active, lens_serial, calibration_version);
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
                restored = self._conn.execute("SELECT checkpoint_id FROM surface_checkpoints WHERE calibration_version = ? AND active = 1 ORDER BY checkpoint_id DESC LIMIT 1", (int(target_version),)).fetchone()
                self._conn.execute("COMMIT")
                return RollbackReceipt(
                    int(target_version), prev_ver, int(cur_cal.rowcount), int(cur_ckpt.rowcount),
                    int(cur_flags.rowcount), int(restored["checkpoint_id"]) if restored else None, reason,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
