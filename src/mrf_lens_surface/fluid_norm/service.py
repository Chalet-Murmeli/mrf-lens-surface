"""Shift-invariant Welford normalization with sentinel isolation and version pinning."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from mrf_lens_surface.polish_ckpt.contracts import CalibrationVersionError, FluidCalibrationSnapshot
from mrf_lens_surface.polish_ckpt.service import PolishCheckpointStore
from mrf_lens_surface.ring_capture.contracts import CapturedSlot

from .contracts import DEFAULT_SENTINELS, FluidNormConfig, NormalizationReport, NormalizedAnnulusSample


def is_interferometer_sentinel(
    value: float, *, nonnegative: bool = True,
    sentinel_values: Sequence[float] = DEFAULT_SENTINELS, abs_tol: float = 1e-6,
) -> bool:
    """Return True when a reading is non-finite, negative (if disallowed), or a known sentinel."""
    if not math.isfinite(value):
        return True
    if nonnegative and value < 0.0:
        return True
    return any(abs(value - sentinel) <= abs_tol for sentinel in sentinel_values)


def _dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def fit_shifted_channel_stats(
    slots: Sequence[CapturedSlot], config: FluidNormConfig | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[int, ...]]:
    """Compute anchor-shifted channel means and population stds immune to cancellation."""
    cfg = config or FluidNormConfig()
    dim = cfg.basis.dim
    nonneg_set = set(cfg.basis.nonnegative_indices)
    ordered_active = sorted(
        (slot for slot in slots if slot.active and slot.effective_weight > 0.0),
        key=lambda item: item.canonical_key,
    )

    anchors, means, stds, zero_var_channels = [], [], [], []
    with localcontext() as ctx:
        ctx.prec = 34
        for col in range(dim):
            nonneg = col in nonneg_set
            valid_vals = [
                float(slot.sample.feature_tuple()[col])
                for slot in ordered_active
                if not is_interferometer_sentinel(
                    slot.sample.feature_tuple()[col], nonnegative=nonneg,
                    sentinel_values=cfg.sentinel_values, abs_tol=cfg.sentinel_abs_tol,
                )
            ]
            if not valid_vals:
                anchors.append(0.0)
                means.append(0.0)
                stds.append(0.0)
                zero_var_channels.append(col)
                continue

            anchor_val = valid_vals[0]
            anchor_dec = _dec(anchor_val)
            count = 0
            mean_shift = Decimal(0)
            m2 = Decimal(0)
            for raw in valid_vals:
                shifted = _dec(raw) - anchor_dec
                count += 1
                delta = shifted - mean_shift
                mean_shift += delta / Decimal(count)
                m2 += delta * (shifted - mean_shift)

            variance = m2 / Decimal(count) if count > 0 else Decimal(0)
            var_float = float(variance)
            anchors.append(anchor_val)
            means.append(float(mean_shift))
            if var_float <= cfg.variance_floor or not math.isfinite(var_float):
                stds.append(0.0)
                zero_var_channels.append(col)
            else:
                stds.append(float(variance.sqrt()))

    return tuple(anchors), tuple(means), tuple(stds), tuple(zero_var_channels)


class FluidNormalizerService:
    """Version-pinned normalizer coordinating calibration fitting and slot transforms."""

    def __init__(self, store: PolishCheckpointStore, config: FluidNormConfig | None = None) -> None:
        self._store = store
        self._config = config or FluidNormConfig()

    @property
    def config(self) -> FluidNormConfig:
        return self._config

    def fit_and_register(
        self, slots: Sequence[CapturedSlot], *, note: str = "annulus_calibration",
        expected_version: int | None = None, created_ts: float | None = None,
    ) -> FluidCalibrationSnapshot:
        """Fit anchor-shifted calibration statistics on active slots and persist a new version."""
        anchors, means, stds, _ = fit_shifted_channel_stats(slots, self._config)
        return self._store.save_calibration(
            anchor_offsets=anchors, means=means, stds=stds, variance_floor=self._config.variance_floor,
            note=note, expected_version=expected_version, created_ts=created_ts,
        )

    def resolve_calibration(self, calibration_version: int | None = None) -> FluidCalibrationSnapshot:
        """Load the pinned calibration version and refuse rolled-back snapshots."""
        if calibration_version is None:
            snapshot = self._store.get_active_calibration()
            if snapshot is None:
                raise CalibrationVersionError("no active fluid calibration registered")
            return snapshot
        snapshot = self._store.get_calibration(calibration_version)
        if snapshot.rolled_back:
            raise CalibrationVersionError(f"calibration version {calibration_version} has been rolled back and is isolated")
        return snapshot

    def normalize_slots(
        self, slots: Sequence[CapturedSlot], *, calibration_version: int | None = None,
    ) -> tuple[list[NormalizedAnnulusSample], NormalizationReport]:
        """Transform captured annular slots under a pinned calibration snapshot."""
        snapshot = self.resolve_calibration(calibration_version)
        dim = self._config.basis.dim
        if len(snapshot.anchor_offsets) != dim or len(snapshot.means) != dim or len(snapshot.stds) != dim:
            raise ValueError("calibration snapshot dimension does not match feature basis")

        std_floor = math.sqrt(max(snapshot.variance_floor, self._config.variance_floor))
        nonneg_set = set(self._config.basis.nonnegative_indices)
        zero_var_channels = tuple(i for i, sd in enumerate(snapshot.stds) if sd <= std_floor or not math.isfinite(sd))
        zero_vec = tuple(0.0 for _ in range(dim))

        normalized: list[NormalizedAnnulusSample] = []
        active_slots = masked_slots = sentinel_repairs = target_dropouts = 0

        with localcontext() as ctx:
            ctx.prec = 34
            anchor_decs = [_dec(v) for v in snapshot.anchor_offsets]
            mean_decs = [_dec(v) for v in snapshot.means]
            std_decs = [_dec(v) for v in snapshot.stds]

            for slot in slots:
                sample = slot.sample
                if not slot.active or slot.effective_weight <= 0.0:
                    masked_slots += 1
                    normalized.append(NormalizedAnnulusSample(
                        slot.canonical_key, sample.lens_serial, sample.annulus_zone, sample.scan_ts,
                        snapshot.version, zero_vec, 0.0, 0.0, 0.0, False, False, (),
                    ))
                    continue

                raw_feats = sample.feature_tuple()
                out_feats, repaired = [], []
                for col in range(dim):
                    raw_val = raw_feats[col]
                    if is_interferometer_sentinel(
                        raw_val, nonnegative=(col in nonneg_set),
                        sentinel_values=self._config.sentinel_values, abs_tol=self._config.sentinel_abs_tol,
                    ):
                        out_feats.append(0.0)
                        repaired.append(col)
                        continue
                    if col in zero_var_channels or std_decs[col] <= 0:
                        out_feats.append(0.0)
                        continue
                    z_val = float(((_dec(raw_val) - anchor_decs[col]) - mean_decs[col]) / std_decs[col])
                    if not math.isfinite(z_val):
                        z_val = 0.0
                        repaired.append(col)
                    else:
                        z_val = max(-self._config.normalized_clip, min(self._config.normalized_clip, z_val))
                    out_feats.append(z_val)

                target_bad = is_interferometer_sentinel(
                    sample.rms_removal_nm, nonnegative=False,
                    sentinel_values=self._config.sentinel_values, abs_tol=self._config.sentinel_abs_tol,
                )
                pv_bad = is_interferometer_sentinel(
                    sample.pv_error_nm, nonnegative=False,
                    sentinel_values=self._config.sentinel_values, abs_tol=self._config.sentinel_abs_tol,
                )
                if target_bad:
                    target_dropouts += 1
                    masked_slots += 1
                    normalized.append(NormalizedAnnulusSample(
                        slot.canonical_key, sample.lens_serial, sample.annulus_zone, sample.scan_ts,
                        snapshot.version, zero_vec, 0.0, 0.0, 0.0, False, True, tuple(repaired),
                    ))
                    continue

                if repaired:
                    sentinel_repairs += 1
                active_slots += 1
                normalized.append(NormalizedAnnulusSample(
                    slot.canonical_key, sample.lens_serial, sample.annulus_zone, sample.scan_ts,
                    snapshot.version, tuple(out_feats), 0.0 if pv_bad else float(sample.pv_error_nm),
                    float(sample.rms_removal_nm), float(slot.effective_weight), True,
                    bool(repaired or pv_bad), tuple(repaired),
                ))

        report = NormalizationReport(
            snapshot.version, len(slots), active_slots, masked_slots,
            sentinel_repairs, target_dropouts, zero_var_channels,
        )
        return normalized, report
