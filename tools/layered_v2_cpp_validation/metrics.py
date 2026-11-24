"""Per-vector acceptance against raw FP64, including FP32 representation floors."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GroupResult:
    passed: bool
    normalized_max: float
    relative_l2: float
    absolute_max: float
    absolute_l2: float
    representation_limited: bool
    worst_index: tuple[int, ...]
    tolerance: float


def _norm(values):
    scale = np.max(values, axis=-1)
    divided = np.divide(values, scale[..., None], out=np.zeros_like(values),
                        where=scale[..., None] != 0)
    return scale * np.sqrt(np.sum(divided * divided, axis=-1))


def _ratio(numerator, denominator):
    result = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                       where=denominator != 0)
    return np.where((denominator == 0) & (numerator != 0), np.inf, result)


def compare_group(actual, reference, *, tolerance, structural_zero=None,
                  absolute_scales=None) -> GroupResult:
    """Check every last-axis vector independently; never fit gain, phase or delay.

    Leading axes identify channels, mechanisms, paths or firings. Optional
    cancellation scales are declared before execution, as (max-scale, L2-scale),
    broadcastable over those leading axes. Reported relative errors always use
    the unmodified reference, even when cancellation scales determine acceptance.
    """
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be finite and positive")
    y = np.asarray(reference)
    x = np.asarray(actual)
    if x.shape != y.shape or y.ndim == 0 or y.size == 0:
        raise ValueError("Expected equal, nonempty vector shapes")
    dtype = np.complex128 if np.iscomplexobj(y) or np.iscomplexobj(x) else np.float64
    y, x = y.astype(dtype), x.astype(dtype)
    if not np.isfinite(y).all():
        raise ValueError("Reference must be finite")
    zero = np.zeros(y.shape, dtype=bool)
    if structural_zero is not None:
        zero = np.broadcast_to(np.asarray(structural_zero, dtype=bool), y.shape)
        if np.any(y[zero] != 0):
            raise ValueError("Structural-zero declaration contradicts reference")
    real_small = (np.abs(y.real) > 0) & (np.abs(y.real) < 2.**-126)
    imag_small = (np.abs(y.imag) > 0) & (np.abs(y.imag) < 2.**-126)
    counts = real_small.astype(np.int64) + imag_small.astype(np.int64)
    representation_limited = bool(np.any(counts))
    if not np.isfinite(x).all():
        index = tuple(int(v) for v in np.argwhere(~np.isfinite(x))[0])
        return GroupResult(False, np.inf, np.inf, np.inf, np.inf, representation_limited, index, tolerance)
    error = np.abs(x - y)
    maximum = np.max(error, axis=-1)
    norm = _norm(error)
    ref_max = np.max(np.abs(y), axis=-1)
    ref_norm = _norm(np.abs(y))
    max_scale, norm_scale = ref_max, ref_norm
    if absolute_scales is not None:
        if len(absolute_scales) != 2:
            raise ValueError("Expected maximum and L2 cancellation scales")
        max_scale, norm_scale = [np.broadcast_to(np.asarray(s, dtype=float), y.shape[:-1])
                                 for s in absolute_scales]
        if any(not np.isfinite(s).all() or np.any(s < 0) for s in (max_scale, norm_scale)):
            raise ValueError("Cancellation scales must be finite and nonnegative")
    q_max = 2.**-150 * np.sqrt(np.max(counts, axis=-1))
    q_norm = 2.**-150 * np.sqrt(np.sum(counts, axis=-1))
    max_limit, norm_limit = tolerance * max_scale, tolerance * norm_scale
    zeros_pass = np.all((~zero) | (x == 0), axis=-1)
    passed = (maximum <= max_limit + q_max) & (norm <= norm_limit + q_norm) & zeros_pass
    severity = np.maximum(_ratio(maximum, max_limit + q_max), _ratio(norm, norm_limit + q_norm))
    severity = np.where(zeros_pass, severity, np.inf)
    row = int(np.argmax(severity))
    row_index = np.unravel_index(row, y.shape[:-1]) if y.ndim > 1 else ()
    column = int(np.argmax(np.where(zero[row_index] & (x[row_index] != 0), np.inf, error[row_index])))
    return GroupResult(bool(np.all(passed)), float(np.max(_ratio(maximum, ref_max))),
                       float(np.max(_ratio(norm, ref_norm))), float(np.max(maximum)),
                       float(np.max(norm)), representation_limited,
                       tuple(int(v) for v in row_index) + (column,), tolerance)
