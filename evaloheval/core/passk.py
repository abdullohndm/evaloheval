"""Unbiased pass@k estimator using a numerically stable multiplicative formulation.

The standard pass@k estimator computes the probability that at least one of
*k* samples drawn (without replacement) from *n* total samples is correct,
given that *c* of the *n* samples are correct.

Formula
-------
pass@k = 1 − ∏_{i=0}^{k-1} (n − c − i) / (n − i)

This avoids computing large factorials or binomial coefficients and remains
stable even for large *n*.

Reference
---------
Chen et al., "Evaluating Large Language Models Trained on Code", 2021.
"""


def pass_at_k(n: int, c: int, k: int) -> float:
    """Compute the unbiased pass@k estimator for a single task.

    Parameters
    ----------
    n : int
        Total number of generated samples.  Must be > 0.
    c : int
        Number of correct samples.  Must satisfy 0 ≤ c ≤ n.
    k : int
        Number of samples drawn.  Must be > 0.  Clamped to *n* if k > n.

    Returns
    -------
    float
        Estimated probability that at least one of *k* draws is correct.
        Always in [0.0, 1.0].

    Raises
    ------
    ValueError
        If any parameter constraint is violated.

    Examples
    --------
    >>> pass_at_k(10, 3, 1)   # 3 correct out of 10, draw 1
    0.3
    >>> pass_at_k(5, 0, 3)    # none correct
    0.0
    >>> pass_at_k(5, 5, 2)    # all correct
    1.0
    """
    # ── validation ──────────────────────────────────────────────
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    if not (0 <= c <= n):
        raise ValueError(f"c must satisfy 0 <= c <= n, got c={c}, n={n}")
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")

    # ── edge cases ──────────────────────────────────────────────
    if c == 0:
        return 0.0
    if c >= n:
        return 1.0

    k = min(k, n)  # clamp

    # ── multiplicative formulation ──────────────────────────────
    product = 1.0
    for i in range(k):
        product *= (n - c - i) / (n - i)
    return 1.0 - product
