"""Statistical significance testing for model comparison.

Provides Wilcoxon signed-rank test, paired t-test, and paired bootstrap
hypothesis testing to determine if the difference in model performance is
statistically significant.
"""

from __future__ import annotations

from typing import Optional
import numpy as np
from scipy import stats


def wilcoxon_test(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    """Compute the paired Wilcoxon signed-rank test.

    Parameters
    ----------
    scores_a : np.ndarray
        Array of scores for Model A.
    scores_b : np.ndarray
        Array of scores for Model B.

    Returns
    -------
    float
        Two-sided p-value.
    """
    diffs = scores_a - scores_b
    if np.all(diffs == 0):
        return 1.0

    try:
        res = stats.wilcoxon(scores_a, scores_b, alternative="two-sided")
        return float(res.pvalue)
    except ValueError:
        # e.g., if there are not enough non-zero differences
        return 1.0


def paired_ttest(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    """Compute the paired student's t-test.

    Parameters
    ----------
    scores_a : np.ndarray
        Array of scores for Model A.
    scores_b : np.ndarray
        Array of scores for Model B.

    Returns
    -------
    float
        Two-sided p-value.
    """
    diffs = scores_a - scores_b
    if np.all(diffs == 0):
        return 1.0

    try:
        res = stats.ttest_rel(scores_a, scores_b, alternative="two-sided")
        p_val = float(res.pvalue)
        return 1.0 if np.isnan(p_val) else p_val
    except Exception:
        return 1.0


def bootstrap_paired_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_resamples: int = 10_000,
    random_state: Optional[int] = None,
) -> float:
    """Compute a paired bootstrap hypothesis test for the mean difference.

    Null hypothesis H0: the mean difference is 0.
    Alternative hypothesis H1: the mean difference is not 0.

    Shifts the distribution of observed differences to have mean 0,
    resamples with replacement, and calculates the empirical p-value.

    Parameters
    ----------
    scores_a : np.ndarray
        Array of scores for Model A.
    scores_b : np.ndarray
        Array of scores for Model B.
    n_resamples : int, default 10,000
        Number of bootstrap resamples.
    random_state : int or None
        Seed for numpy default_rng to ensure reproducibility.

    Returns
    -------
    float
        Empirical two-sided p-value.
    """
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be > 0, got {n_resamples}")

    diffs = scores_a - scores_b
    observed_mean_diff = np.mean(diffs)

    if np.all(diffs == 0):
        return 1.0

    n = len(diffs)
    rng = np.random.default_rng(random_state)

    # Shift differences under H0: mean of differences must be 0
    shifted_diffs = diffs - observed_mean_diff

    # Vectorized resample indices
    indices = rng.integers(0, n, size=(n_resamples, n))
    resampled_diffs = shifted_diffs[indices]
    resampled_mean_diffs = np.mean(resampled_diffs, axis=1)

    # Two-sided empirical p-value
    extremes = np.abs(resampled_mean_diffs) >= np.abs(observed_mean_diff)
    return float(np.mean(extremes))
