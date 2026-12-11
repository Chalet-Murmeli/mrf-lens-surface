"""Pre/post-polishing surface figure reconciliation and anomalous lens hold evaluation."""

from __future__ import annotations

import math
from typing import Sequence

from mrf_lens_surface.dwell_update.contracts import DwellModelState
from mrf_lens_surface.dwell_update.service import predict_annulus_removal
from mrf_lens_surface.figure_sentry.contracts import SentryAuditReport
from mrf_lens_surface.fluid_norm.contracts import NormalizedAnnulusSample
from mrf_lens_surface.polish_ckpt.contracts import LensDecisionEntry, LensDecisionRecord, ReconcileSnapshot
from mrf_lens_surface.polish_ckpt.service import PolishCheckpointStore

from .contracts import (
    DECISION_HOLD, DECISION_LOCAL_RELEASE, DECISION_RELEASE, LensHoldPolicy, LensReconcileReport,
    ModelUpdateGate, SCOPE_FULL, SCOPE_LOCAL, SCOPE_NONE, StoreReconcileSummary, ZoneDriftMetric,
)


def _weighted_rmse(residuals: Sequence[float], weights: Sequence[float]) -> float:
    total_w = math.fsum(weights)
    if total_w <= 0.0:
        return 0.0
    return math.sqrt(max(0.0, math.fsum(w * r * r for r, w in zip(residuals, weights)) / total_w))


def _evaluate_group_metrics(
    samples: Sequence[NormalizedAnnulusSample], pre_state: DwellModelState, post_state: DwellModelState,
) -> tuple[float, float, float, float, float]:
    pre_res, post_res, weights, pv_terms, pv_abs = [], [], [], [], []
    for s in samples:
        pre_res.append(predict_annulus_removal(s.features, pre_state.weights, pre_state.bias) - s.target_removal_nm)
        post_res.append(predict_annulus_removal(s.features, post_state.weights, post_state.bias) - s.target_removal_nm)
        weights.append(s.effective_weight)
        pv_terms.append(s.effective_weight * s.pv_error_nm)
        pv_abs.append(abs(s.pv_error_nm))
    total_w = math.fsum(weights)
    mean_pv = math.fsum(pv_terms) / total_w if total_w > 0.0 else 0.0
    return total_w, _weighted_rmse(pre_res, weights), _weighted_rmse(post_res, weights), mean_pv, max(pv_abs, default=0.0)


def compute_lens_reconcile_report(
    lens_serial: str, samples: Sequence[NormalizedAnnulusSample], *,
    pre_state: DwellModelState, post_state: DwellModelState,
    sentry_report: SentryAuditReport | None = None, parity_max_diff: float = 0.0,
    policy: LensHoldPolicy | None = None,
) -> LensReconcileReport:
    """Compute pre/post PV & RMS drift metrics and HOLD/LOCAL_RELEASE/RELEASE verdict for one lens.

    Full-mirror release requires both clean quality metrics and complete annular coverage.
    Missing outer zones yield LOCAL_RELEASE with the system-adjudicated usable aperture range.
    """
    cfg = policy or LensHoldPolicy()
    lens_samples = [s for s in samples if s.lens_serial == lens_serial]
    active = sorted((s for s in lens_samples if s.active and s.effective_weight > 0.0), key=lambda x: x.canonical_key)
    masked_count = len(lens_samples) - len(active)

    _, pre_rmse, post_rmse, mean_pv, max_pv = _evaluate_group_metrics(active, pre_state, post_state)
    by_zone: dict[str, list[NormalizedAnnulusSample]] = {}
    for s in active:
        by_zone.setdefault(s.annulus_zone, []).append(s)

    zone_metrics: list[ZoneDriftMetric] = []
    for zone in sorted(by_zone):
        z_samples = by_zone[zone]
        zw, z_pre, z_post, z_mean_pv, z_max_pv = _evaluate_group_metrics(z_samples, pre_state, post_state)
        zone_metrics.append(ZoneDriftMetric(zone, len(z_samples), zw, z_pre, z_post, z_pre - z_post, z_mean_pv, z_max_pv))

    measured_zones = tuple(sorted(by_zone))
    measured_set = set(measured_zones)
    missing_zones = tuple(zone for zone in cfg.required_zones if zone not in measured_set)
    outer_set = set(cfg.outer_zones)
    missing_outer_zones = tuple(zone for zone in missing_zones if zone in outer_set)

    quarantined = downweighted = 0
    evaluated_for_lens = len(active)
    if sentry_report is not None:
        lens_verdicts = [v for v in sentry_report.verdicts if v.lens_serial == lens_serial]
        evaluated_for_lens = max(evaluated_for_lens, len(lens_verdicts))
        quarantined = sum(1 for v in lens_verdicts if v.action == "quarantine")
        downweighted = sum(1 for v in lens_verdicts if v.action == "downweight")

    flagged_ratio = (quarantined + downweighted) / evaluated_for_lens if evaluated_for_lens > 0 else 0.0
    rmse_improvement = pre_rmse - post_rmse
    pv_over_limit = max_pv > cfg.max_pv_hold_nm
    figure_degraded = rmse_improvement < 0.0

    hold_reasons: list[str] = []
    if not active:
        hold_reasons.append("insufficient_active_samples=0")
    if max_pv > cfg.max_pv_hold_nm:
        hold_reasons.append(f"max_pv_error_nm={max_pv:.2f}>{cfg.max_pv_hold_nm:.1f}")
    if post_rmse > cfg.max_rmse_hold_nm:
        hold_reasons.append(f"post_rmse_nm={post_rmse:.2f}>{cfg.max_rmse_hold_nm:.1f}")
    if quarantined >= cfg.hold_quarantine_count:
        hold_reasons.append(f"quarantined_annuli={quarantined}>={cfg.hold_quarantine_count}")
    if flagged_ratio > cfg.max_flagged_ratio:
        hold_reasons.append(f"flagged_ratio={flagged_ratio:.3f}>{cfg.max_flagged_ratio:.3f}")
    if parity_max_diff > cfg.parity_tolerance:
        hold_reasons.append(f"parity_drift={parity_max_diff:.3e}>{cfg.parity_tolerance:.1e}")

    if hold_reasons:
        decision, release_scope, full_release_allowed, usable_zones = DECISION_HOLD, SCOPE_NONE, False, ()
    elif missing_zones:
        decision, release_scope, full_release_allowed = DECISION_LOCAL_RELEASE, SCOPE_LOCAL, False
        usable_zones = measured_zones
    else:
        decision, release_scope, full_release_allowed = DECISION_RELEASE, SCOPE_FULL, True
        usable_zones = measured_zones

    return LensReconcileReport(
        lens_serial, post_state.calibration_version, post_state.step, len(active), masked_count,
        pre_rmse, post_rmse, rmse_improvement, mean_pv, max_pv, parity_max_diff,
        quarantined, downweighted, flagged_ratio, decision,
        tuple(hold_reasons), tuple(zone_metrics),
        measured_zones, missing_zones, missing_outer_zones, usable_zones,
        release_scope, full_release_allowed, pv_over_limit, figure_degraded,
    )


def evaluate_model_update_gate(
    reports: Sequence[LensReconcileReport], policy: LensHoldPolicy | None = None,
) -> ModelUpdateGate:
    """Block online-model rewrites for batches with out-of-limit PV and degraded figure."""
    cfg = policy or LensHoldPolicy()
    blocking: list[str] = []
    reasons: list[str] = []
    for report in reports:
        if report.pv_over_limit and report.figure_degraded:
            blocking.append(report.lens_serial)
            reasons.append(
                f"lens {report.lens_serial}: pv_over_limit(max_pv_error_nm={report.max_pv_error_nm:.2f}>"
                f"{cfg.max_pv_hold_nm:.1f}) and figure_degraded(rmse_improvement_nm={report.rmse_improvement_nm:.4f}<0)"
            )
    return ModelUpdateGate(bool(blocking), tuple(blocking), tuple(reasons))


class SurfaceDiffService:
    """Reconciles per-lens batches and summarizes persisted WAL hold status."""

    def __init__(self, store: PolishCheckpointStore, policy: LensHoldPolicy | None = None) -> None:
        self._store = store
        self._policy = policy or LensHoldPolicy()

    @property
    def policy(self) -> LensHoldPolicy:
        return self._policy

    def reconcile_batch(
        self, samples: Sequence[NormalizedAnnulusSample], *, pre_state: DwellModelState,
        post_state: DwellModelState, sentry_report: SentryAuditReport | None = None,
        parity_max_diff: float = 0.0,
    ) -> list[LensReconcileReport]:
        """Produce deterministic per-lens reconciliation reports sorted by lens_serial."""
        return [
            compute_lens_reconcile_report(
                lens_serial, samples, pre_state=pre_state, post_state=post_state,
                sentry_report=sentry_report, parity_max_diff=parity_max_diff, policy=self._policy,
            )
            for lens_serial in sorted({sample.lens_serial for sample in samples})
        ]

    def evaluate_update_gate(self, reports: Sequence[LensReconcileReport]) -> ModelUpdateGate:
        """Evaluate whether the current batch may rewrite the online dwell model."""
        return evaluate_model_update_gate(reports, self._policy)

    def persist_lens_decisions(
        self, *, batch_id: str, payload_hash: str, reports: Sequence[LensReconcileReport],
        model_update_blocked: bool, online_checkpoint_step: int, created_ts: float | None = None,
    ) -> list[LensDecisionRecord]:
        """Persist per-lens verdicts idempotently so HOLD/LOCAL_RELEASE conclusions survive restarts."""
        entries = [
            LensDecisionEntry(
                lens_serial=report.lens_serial,
                calibration_version=report.calibration_version,
                checkpoint_step=int(online_checkpoint_step),
                decision=report.decision,
                release_scope=report.release_scope,
                full_release_allowed=report.full_release_allowed,
                model_update_blocked=bool(model_update_blocked),
                pre_rmse_nm=report.pre_rmse_nm,
                post_rmse_nm=report.post_rmse_nm,
                max_pv_error_nm=report.max_pv_error_nm,
                measured_zones=report.measured_zones,
                missing_zones=report.missing_zones,
                usable_zones=report.usable_zones,
                hold_reasons=report.hold_reasons,
            )
            for report in reports
        ]
        if not entries:
            return []
        return self._store.record_lens_decisions(
            batch_id=batch_id, payload_hash=payload_hash, entries=entries, created_ts=created_ts,
        )

    def list_lens_decisions(self, *, lens_serial: str | None = None, active_only: bool = True) -> list[LensDecisionRecord]:
        return self._store.list_lens_decisions(lens_serial=lens_serial, active_only=active_only)

    def _summarize_snapshot(self, snapshot: ReconcileSnapshot) -> StoreReconcileSummary:
        active_cal = snapshot.active_calibration
        latest_ckpt = snapshot.latest_checkpoint
        flags = snapshot.flagged_annuli
        q_lens: dict[str, int] = {}
        d_lens: dict[str, int] = {}
        for item in flags:
            if item.action == "quarantine":
                q_lens[item.lens_serial] = q_lens.get(item.lens_serial, 0) + 1
            elif item.action == "downweight":
                d_lens[item.lens_serial] = d_lens.get(item.lens_serial, 0) + 1

        decisions = {
            serial: (DECISION_HOLD if q_lens.get(serial, 0) >= self._policy.hold_quarantine_count else "WATCH")
            for serial in sorted(set(q_lens) | set(d_lens))
        }
        for record in snapshot.lens_decisions:
            decisions[record.lens_serial] = record.decision

        held = tuple(sorted(serial for serial, decision in decisions.items() if decision == DECISION_HOLD))
        local = tuple(sorted(serial for serial, decision in decisions.items() if decision == DECISION_LOCAL_RELEASE))
        return StoreReconcileSummary(
            active_cal.version if active_cal else None, latest_ckpt.step if latest_ckpt else 0,
            latest_ckpt.checkpoint_id if latest_ckpt else None, len(flags),
            tuple(sorted(q_lens)), tuple(sorted(d_lens)), decisions,
            latest_ckpt.calibration_version if latest_ckpt else None,
            held, local, len(snapshot.lens_decisions),
        )

    def summarize_store(self, lens_serial: str | None = None) -> StoreReconcileSummary:
        """Build an atomic active-version reconciliation summary from persisted SQLite tables.

        The active calibration, its latest online-model checkpoint, flagged annuli, and persisted
        lens verdicts are read under one store lock so a concurrent rollback cannot interleave
        mismatched calibration versions into the summary.
        """
        return self._summarize_snapshot(self._store.read_reconcile_snapshot(lens_serial=lens_serial))

    def reconcile_view(
        self, *, lens_serial: str | None = None, include_history: bool = False,
    ) -> dict[str, object]:
        """Atomic reconcile response: summary, active flags, and verdicts from one snapshot."""
        snapshot = self._store.read_reconcile_snapshot(lens_serial=lens_serial)
        view: dict[str, object] = {
            "summary": self._summarize_snapshot(snapshot),
            "active_flags": list(snapshot.flagged_annuli),
            "decisions": list(snapshot.lens_decisions),
        }
        if include_history:
            view["decision_history"] = self._store.list_lens_decisions(lens_serial=lens_serial, active_only=False)
        return view


def compute_zone_pv_envelope(
    reports: Sequence[LensReconcileReport],
) -> dict[str, dict[str, float]]:
    """Aggregate worst-case PV error and RMSE improvement across lenses by annulus zone."""
    by_zone: dict[str, list[ZoneDriftMetric]] = {}
    for report in reports:
        for metric in report.zone_metrics:
            by_zone.setdefault(metric.annulus_zone, []).append(metric)
    envelope: dict[str, dict[str, float]] = {}
    for zone in sorted(by_zone):
        metrics = by_zone[zone]
        total_samples = sum(m.active_samples for m in metrics)
        total_weight = math.fsum(m.total_weight for m in metrics)
        mean_pv = (
            math.fsum(m.mean_pv_error_nm * m.total_weight for m in metrics) / total_weight
            if total_weight > 0.0
            else 0.0
        )
        max_pv = max((m.max_pv_error_nm for m in metrics), default=0.0)
        mean_delta = (
            math.fsum(m.rmse_improvement_nm * m.total_weight for m in metrics) / total_weight
            if total_weight > 0.0
            else 0.0
        )
        envelope[zone] = {
            "lens_count": float(len(metrics)),
            "active_samples": float(total_samples),
            "weighted_mean_pv_nm": round(mean_pv, 4),
            "peak_pv_nm": round(max_pv, 4),
            "weighted_rmse_improvement_nm": round(mean_delta, 4),
        }
    return envelope
