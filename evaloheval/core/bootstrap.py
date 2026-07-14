"""Percentile bootstrap confidence intervals.

Uses vectorized NumPy resampling with ``numpy.random.Generator`` for
deterministic, reproducible results.

Method
------
Percentile bootstrap — the simplest and most transparent CI method.
The confidence interval is taken directly from the empirical quantiles
of the bootstrap distribution.  This is the standard in ML evaluation
papers.

Assumptions
-----------
- The input values are i.i.d. (independent and identically distributed).
- The statistic of interest is the mean (default).
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np


def bootstrap_ci(
    values: list[float],
    statistic_fn: Callable[[np.ndarray], float] = np.mean,  # type: ignore[arg-type]
    n_resamples: int = 10_000,
    ci: float = 0.95,
    random_state: Optional[int] = None,
) -> Tuple[float, float, float]:
    """Compute a percentile bootstrap confidence interval.

    Parameters
    ----------
    values : list[float]
        Observed per-task scores.  Must be non-empty.
    statistic_fn : callable, default ``np.mean``
        Function that maps an array of resampled values to a scalar.
    n_resamples : int, default 10 000
        Number of bootstrap resamples.
    ci : float, default 0.95
        Confidence level in (0, 1).
    random_state : int or None
        Seed for ``numpy.random.default_rng``.  If set, output is fully
        deterministic.

    Returns
    -------
    estimate : float
        The statistic computed on the original *values*.
    ci_lower : float
        Lower bound of the confidence interval.
    ci_upper : float
        Upper bound of the confidence interval.

    Raises
    ------
    ValueError
        If *values* is empty, *n_resamples* ≤ 0, or *ci* is not in (0, 1).
    """
    # ── validation ──────────────────────────────────────────────
    if len(values) == 0:
        raise ValueError("values must be non-empty")
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be > 0, got {n_resamples}")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}")

    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(random_state)

    # ── vectorized resampling ───────────────────────────────────
    indices = rng.integers(0, n, size=(n_resamples, n))
    resampled = arr[indices]  # shape: (n_resamples, n)
    boot_stats = np.array([statistic_fn(row) for row in resampled])

    # ── percentile CI ───────────────────────────────────────────
    alpha = 1.0 - ci
    ci_lower = float(np.percentile(boot_stats, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_stats, 100 * (1 - alpha / 2)))
    estimate = float(statistic_fn(arr))

    return estimate, ci_lower, ci_upper
