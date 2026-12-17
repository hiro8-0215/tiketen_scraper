"""Reconcile total departure risk, then jointly project its competing causes.

No labels or fitted parameters enter this operation. A bounded least-squares
problem jointly reconciles increasing cause paths with fixed total risk.
Total risk is first reconciled by isotonic regression. Thus a
positive survival estimate is not erased by adding two independent maxima.
"""
import numpy as np
from itertools import product

PROJECTION_VERSION = "total_risk_joint_isotonic_v1"


def _increasing(values):
    """Exact equal-weight isotonic regression, vectorized over short paths."""
    n, horizons, risks = values.shape
    prefix = np.concatenate([np.zeros((n, 1, risks)), values.cumsum(axis=1)], axis=1)
    result = np.empty_like(values)
    # min-max formula is exact, including ties; H is normally just four.
    for i in range(horizons):
        candidates = []
        for left in range(i + 1):
            averages = [(prefix[:, right + 1] - prefix[:, left]) / (right - left + 1)
                        for right in range(i, horizons)]
            candidates.append(np.minimum.reduce(averages))
        result[:, i] = np.maximum.reduce(candidates)
    return result


def project_probability_paths(probabilities, tolerance=1e-11, max_faces=10000):
    """Reconcile (sample, horizon, active/sold/deleted) probability paths.

    All horizons are solved together. First minimize squared distance of total
    risk under monotonicity; then minimize the causes' squared distance subject
    to those totals and both cumulative paths being increasing. A valid path
    is unchanged. There is no label tuning, arbitrary survival floor, or
    independent risk renormalization. For four horizons there are only 81
    active faces, so solve them exactly instead of iterative projections that
    can stall on nearly flat paths. Fail closed above the complexity bound.
    """
    original = np.asarray(probabilities, dtype=float)
    if original.ndim != 3 or original.shape[-1] != 3 or original.shape[1] < 1:
        raise ValueError("Expected (samples, horizons, 3) probability paths")
    if (not np.isfinite(original).all() or (original < -1e-8).any()
            or (original > 1 + 1e-8).any()
            or not np.allclose(original.sum(axis=-1), 1.0, atol=1e-7, rtol=0)):
        raise ValueError("Invalid input probability paths")
    if not original.shape[0]:
        return original.copy()
    total = _increasing(original[:, :, 1:].sum(axis=-1)[..., None])[..., 0]
    total = np.maximum.accumulate(np.clip(total, 0.0, 1.0), axis=1)
    horizons = original.shape[1]
    if 3**horizons > max_faces:
        raise RuntimeError('Joint probability-path projection exceeds active-face budget')
    # With sold cumulative x and deleted=total-x, the two-cause objective
    # reduces to ||x-z||². Write x=A*d, where each sold increment d satisfies
    # 0<=d<=increment(total). Deleted increments are the remaining amounts.
    # Every optimum lies on one of the lower/free/upper active faces.
    z = (original[:, :, 1]+total-original[:, :, 2])/2
    upper = np.diff(total, axis=1, prepend=0.0)
    matrix = np.tril(np.ones((horizons, horizons)))
    best_loss = np.full(len(original), np.inf)
    best = np.zeros_like(upper)
    for face in product((0, 1, 2), repeat=horizons):
        face = np.asarray(face)
        free = face == 1
        increments = np.where(face == 2, upper, 0.0)
        if free.any():
            residual = z-increments@matrix.T
            increments[:, free] = residual@np.linalg.pinv(matrix[:, free]).T
        feasible = ((increments >= -tolerance) & (increments <= upper+tolerance)).all(axis=1)
        # Clamp round-off only; infeasible faces never enter selection.
        increments = np.clip(increments, 0.0, upper)
        loss = np.square(increments@matrix.T-z).sum(axis=1)
        take = feasible & (loss < best_loss)
        best_loss[take], best[take] = loss[take], increments[take]
    if not np.isfinite(best_loss).all():
        raise RuntimeError('No feasible joint probability path')
    sold = np.cumsum(best, axis=1)
    deleted = np.cumsum(upper-best, axis=1)
    active = np.maximum(1.0-total, 0.0)
    return np.stack([active, sold, deleted], axis=-1)
