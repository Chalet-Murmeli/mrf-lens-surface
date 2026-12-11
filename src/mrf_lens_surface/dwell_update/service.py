"""Dwell-sensitivity gradient clipping, decay scheduling, and checkpointed updates."""

from __future__ import annotations

import math
from typing import Sequence

from mrf_lens_surface.fluid_norm.contracts import NormalizedAnnulusSample
from mrf_lens_surface.polish_ckpt.service import PolishCheckpointStore
from mrf_lens_surface.ribbon_combine.contracts import ReductionSummary

from .contracts import DwellModelState, DwellUpdateConfig, DwellUpdateOutcome, SurfacePrediction


def compute_decayed_step_size(
    step: int, *, base_lr: float = 0.08, decay_rate: float = 0.15, min_lr: float = 0.005,
) -> float:
    """Inverse-square-root step-size decay with a deterministic lower floor."""
    safe_step = max(0, int(step))
    return max(min_lr, base_lr / math.sqrt(1.0 + decay_rate * safe_step))


def clip_gradient_vector(
    grad_weights: Sequence[float], grad_bias: float, max_grad_norm: float,
) -> tuple[tuple[float, ...], float, float, float, bool]:
    """Apply deterministic global L2 norm clipping across weight and bias gradients."""
    if max_grad_norm <= 0.0 or not math.isfinite(max_grad_norm):
        raise ValueError("max_grad_norm must be finite and positive")
    san_w = [float(g) if math.isfinite(g) else 0.0 for g in grad_weights]
    san_b = float(grad_bias) if math.isfinite(grad_bias) else 0.0
    raw_norm = math.sqrt(math.fsum([g * g for g in san_w] + [san_b * san_b]))
    if raw_norm <= max_grad_norm or raw_norm == 0.0:
        return tuple(san_w), san_b, raw_norm, raw_norm, False
    scale = max_grad_norm / raw_norm
    clipped_w = tuple(g * scale for g in san_w)
    clipped_b = san_b * scale
    clipped_norm = math.sqrt(math.fsum([g * g for g in clipped_w] + [clipped_b * clipped_b]))
    return clipped_w, clipped_b, raw_norm, clipped_norm, True


def predict_annulus_removal(features: Sequence[float], weights: Sequence[float], bias: float) -> float:
    """Compute linear Preston-style predicted RMS removal rate (nm) for one annulus."""
    if len(features) != len(weights):
        raise ValueError(f"feature dim {len(features)} != weight dim {len(weights)}")
    return math.fsum([float(w) * float(x) for w, x in zip(weights, features)] + [float(bias)])


def predict_batch_residuals(
    samples: Sequence[NormalizedAnnulusSample], state: DwellModelState,
) -> list[SurfacePrediction]:
    """Evaluate predicted removal rates and residuals for active normalized samples."""
    predictions: list[SurfacePrediction] = []
    for sample in sorted(samples, key=lambda item: item.canonical_key):
        if not sample.active or sample.effective_weight <= 0.0:
            continue
        pred = predict_annulus_removal(sample.features, state.weights, state.bias)
        predictions.append(SurfacePrediction(
            sample.canonical_key, sample.lens_serial, sample.annulus_zone,
            pred, sample.target_removal_nm, pred - sample.target_removal_nm, sample.effective_weight,
        ))
    return predictions


class DwellUpdaterService:
    """Applies clipped dwell-sensitivity updates and commits version-locked checkpoints."""

    def __init__(self, store: PolishCheckpointStore, config: DwellUpdateConfig | None = None) -> None:
        self._store = store
        self._config = config or DwellUpdateConfig()

    @property
    def config(self) -> DwellUpdateConfig:
        return self._config

    def load_current_state(self, calibration_version: int) -> DwellModelState:
        """Load the latest active checkpoint for calibration_version or zero-init."""
        ckpt = self._store.get_latest_checkpoint(calibration_version=calibration_version)
        if ckpt is not None:
            return DwellModelState(ckpt.calibration_version, ckpt.step, ckpt.weights, ckpt.bias)
        return DwellModelState(calibration_version, 0, tuple(0.0 for _ in range(self._config.feature_dim)), 0.0)

    def apply_reduction_pure(self, state: DwellModelState, summary: ReductionSummary) -> DwellUpdateOutcome:
        """Compute one pure, side-effect-free clipped gradient step from a ReductionSummary."""
        if summary.calibration_version != state.calibration_version:
            raise ValueError(f"summary calibration_version {summary.calibration_version} != state {state.calibration_version}")
        if len(summary.grad_weights) != len(state.weights):
            raise ValueError("reduction gradient dimension mismatch")

        lr = compute_decayed_step_size(
            state.step, base_lr=self._config.base_lr, decay_rate=self._config.decay_rate, min_lr=self._config.min_lr,
        )
        if summary.active_count == 0 or summary.total_effective_weight <= 0.0:
            return DwellUpdateOutcome(state, state, 0.0, 0.0, False, lr)

        reg_grads = tuple(float(g) + self._config.l2_lambda * float(w) for g, w in zip(summary.grad_weights, state.weights))
        clipped_w, clipped_b, raw_norm, clipped_norm, was_clipped = clip_gradient_vector(
            reg_grads, summary.grad_bias, self._config.max_grad_norm,
        )
        new_weights = tuple(float(w) - lr * float(gw) for w, gw in zip(state.weights, clipped_w))
        updated = DwellModelState(state.calibration_version, state.step + 1, new_weights, float(state.bias) - lr * float(clipped_b))
        return DwellUpdateOutcome(state, updated, raw_norm, clipped_norm, was_clipped, lr)

    def commit_reduction_update(
        self, *, batch_id: str, payload_hash: str, summary: ReductionSummary,
        cutoff_dropped: int = 0, expected_version: int | None = None, created_ts: float | None = None,
    ) -> DwellUpdateOutcome:
        """Compute an update and commit it idempotently to PolishCheckpointStore."""
        existing = self._store.find_commit_by_batch_id(batch_id)
        if existing is not None and existing.payload_hash == payload_hash:
            ckpt = self._store.get_checkpoint(existing.checkpoint_id)
            if ckpt is not None:
                state = DwellModelState(ckpt.calibration_version, ckpt.step, ckpt.weights, ckpt.bias)
                lr = compute_decayed_step_size(
                    max(0, ckpt.step - 1), base_lr=self._config.base_lr,
                    decay_rate=self._config.decay_rate, min_lr=self._config.min_lr,
                )
                return DwellUpdateOutcome(state, state, ckpt.grad_norm, ckpt.grad_norm, False, lr, ckpt, existing)

        current_state = self.load_current_state(summary.calibration_version)
        outcome = self.apply_reduction_pure(current_state, summary)
        ckpt, receipt = self._store.commit_surface_update(
            batch_id=batch_id, payload_hash=payload_hash, calibration_version=outcome.updated_state.calibration_version,
            step=outcome.updated_state.step, weights=outcome.updated_state.weights, bias=outcome.updated_state.bias,
            grad_norm=outcome.clipped_grad_norm, effective_weight=summary.total_effective_weight,
            accepted_count=summary.active_count, masked_count=summary.masked_count,
            cutoff_dropped=cutoff_dropped, expected_version=expected_version, created_ts=created_ts,
        )
        final_state = DwellModelState(ckpt.calibration_version, ckpt.step, ckpt.weights, ckpt.bias)
        return DwellUpdateOutcome(
            outcome.previous_state, final_state, outcome.raw_grad_norm, outcome.clipped_grad_norm,
            outcome.was_clipped, outcome.effective_lr, ckpt, receipt,
        )


def evaluate_sensitivity_profile(
    state: DwellModelState,
    feature_names: Sequence[str] = (
        "wheel_rpm",
        "coil_current_a",
        "ribbon_height_mm",
        "immersion_depth_um",
        "dwell_ms",
    ),
) -> dict[str, dict[str, float]]:
    """Quantify normalized sensitivity share of each MRF process control channel."""
    if len(feature_names) != len(state.weights):
        raise ValueError("feature_names length must match model weight dimension")
    abs_weights = [abs(float(w)) for w in state.weights]
    l1_total = math.fsum(abs_weights)
    l2_total = math.sqrt(math.fsum(w * w for w in abs_weights))
    profile: dict[str, dict[str, float]] = {}
    for name, raw_w, mag in zip(feature_names, state.weights, abs_weights):
        share = (mag / l1_total) if l1_total > 0.0 else 0.0
        profile[name] = {
            "weight": float(raw_w),
            "abs_magnitude": mag,
            "l1_share": round(share, 6),
            "l2_norm_ratio": round(mag / l2_total, 6) if l2_total > 0.0 else 0.0,
        }
    return profile


def compute_weighted_residual_stats(
    predictions: Sequence[SurfacePrediction],
) -> dict[str, float]:
    """Summarize weighted bias, MAE, and RMSE across active surface predictions."""
    if not predictions:
        return {"count": 0.0, "weighted_bias_nm": 0.0, "weighted_mae_nm": 0.0, "weighted_rmse_nm": 0.0}
    total_w = math.fsum(p.effective_weight for p in predictions)
    if total_w <= 0.0:
        return {"count": float(len(predictions)), "weighted_bias_nm": 0.0, "weighted_mae_nm": 0.0, "weighted_rmse_nm": 0.0}
    bias_nm = math.fsum(p.effective_weight * p.residual_nm for p in predictions) / total_w
    mae_nm = math.fsum(p.effective_weight * abs(p.residual_nm) for p in predictions) / total_w
    mse_nm2 = math.fsum(p.effective_weight * p.residual_nm * p.residual_nm for p in predictions) / total_w
    return {
        "count": float(len(predictions)),
        "weighted_bias_nm": bias_nm,
        "weighted_mae_nm": mae_nm,
        "weighted_rmse_nm": math.sqrt(max(0.0, mse_nm2)),
    }

