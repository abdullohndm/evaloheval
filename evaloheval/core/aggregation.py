"""Aggregation layer — the single integration point.

Computes per-task pass@k scores and produces a ``MetricResult`` with
bootstrap confidence intervals, and compares two models.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union
import numpy as np

from evaloheval.schemas.evaluation import TaskResult, MetricResult, ComparisonResult
from evaloheval.core.passk import pass_at_k
from evaloheval.core.bootstrap import bootstrap_ci
from evaloheval.core.significance import wilcoxon_test, paired_ttest, bootstrap_paired_test


def _validate_single_k(value: int) -> int:
    """Validate one k value; reject bools and non-positive values."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"k must be an integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"k must be > 0, got {value}")
    return value


def _normalize_k(k: Union[int, List[int]]) -> List[int]:
    """Normalize k input to a validated list."""
    if isinstance(k, list):
        if not k:
            raise ValueError("k list must be non-empty")
        normalized = [_validate_single_k(v) for v in k]
        if len(set(normalized)) != len(normalized):
            raise ValueError("k list must not contain duplicates")
        return normalized
    return [_validate_single_k(k)]


def _build_metric_result(
    scores: List[float],
    *,
    n_resamples: int,
    ci: float,
    random_state: Optional[int],
    n_tasks: int,
) -> MetricResult:
    estimate, ci_lower, ci_upper = bootstrap_ci(
        scores,
        n_resamples=n_resamples,
        ci=ci,
        random_state=random_state,
    )
    return MetricResult(
        estimate=estimate,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        ci=ci,
        method="percentile_bootstrap",
        n_resamples=n_resamples,
        n_tasks=n_tasks,
    )


def evaluate_passk(
    tasks: List[TaskResult],
    k: Union[int, List[int]],
    n_resamples: int = 10_000,
    ci: float = 0.95,
    random_state: Optional[int] = None,
) -> Union[MetricResult, Dict[str, MetricResult]]:
    """End-to-end evaluation: TaskResult list → MetricResult.

    Pipeline
    --------
    1. For each task, derive *n* and *c* from ``task.correct``.
    2. Compute ``pass_at_k(n, c, k)`` per task.
    3. Aggregate via mean + percentile bootstrap CI.

    Parameters
    ----------
    tasks : list[TaskResult]
        Evaluation tasks.  Must be non-empty.
    k : int | list[int]
        Number of draws for pass@k. A list returns one result per k.
    n_resamples : int, default 10 000
        Bootstrap resamples.
    ci : float, default 0.95
        Confidence level.
    random_state : int or None
        Seed for reproducibility.

    Returns
    -------
    MetricResult | dict[str, MetricResult]
        Structured result for one k, or a mapping ``{"pass@{k}": MetricResult}``
        for multiple k values.

    Raises
    ------
    ValueError
        If *tasks* is empty or if *k* is invalid.
    """
    if not tasks:
        raise ValueError("tasks must be non-empty")
    multi_k_requested = isinstance(k, list)
    k_values = _normalize_k(k)

    # Derive per-task stats once and reuse across all k values.
    task_stats = [(t.n, t.c) for t in tasks]

    if not multi_k_requested and len(k_values) == 1:
        single_k = k_values[0]
        scores = [pass_at_k(n, c, single_k) for n, c in task_stats]
        return _build_metric_result(
            scores,
            n_resamples=n_resamples,
            ci=ci,
            random_state=random_state,
            n_tasks=len(tasks),
        )

    results: Dict[str, MetricResult] = {}
    for current_k in k_values:
        scores = [pass_at_k(n, c, current_k) for n, c in task_stats]
        results[f"pass@{current_k}"] = _build_metric_result(
            scores,
            n_resamples=n_resamples,
            ci=ci,
            random_state=random_state,
            n_tasks=len(tasks),
        )
    return results


def compare(
    model_a_tasks: List[TaskResult],
    model_b_tasks: List[TaskResult],
    k: int,
    method: str = "wilcoxon",
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    random_state: Optional[int] = None,
) -> ComparisonResult:
    """Compare two models on the same tasks using a significance test.

    Aligns the tasks by task_id and calculates the pass@k scores.
    Then performs the chosen hypothesis test to compute the p-value.

    Parameters
    ----------
    model_a_tasks : list[TaskResult]
        Evaluation tasks for Model A. Must be non-empty.
    model_b_tasks : list[TaskResult]
        Evaluation tasks for Model B. Must be non-empty.
    k : int
        Number of draws for pass@k. Must be > 0.
    method : str, default "wilcoxon"
        Significance test to use. One of: "wilcoxon", "t-test", "bootstrap".
    n_resamples : int, default 10 000
        Number of resamples for the bootstrap method.
    alpha : float, default 0.05
        Significance level threshold.
    random_state : int or None
        Seed for numpy default_rng to ensure reproducibility.

    Returns
    -------
    ComparisonResult
        Detailed output containing estimates, difference, p-value and significance.

    Raises
    ------
    ValueError
        If tasks are empty, length mismatched, task IDs do not match, or k is invalid.
    """
    if not model_a_tasks:
        raise ValueError("model_a_tasks must be non-empty")
    if not model_b_tasks:
        raise ValueError("model_b_tasks must be non-empty")
    if len(model_a_tasks) != len(model_b_tasks):
        raise ValueError(
            f"Mismatched number of tasks: Model A has {len(model_a_tasks)}, "
            f"Model B has {len(model_b_tasks)}"
        )

    k_val = _validate_single_k(k)

    # Sort tasks by task_id to align them
    sorted_a = sorted(model_a_tasks, key=lambda t: t.task_id)
    sorted_b = sorted(model_b_tasks, key=lambda t: t.task_id)

    # Check task ID equality
    for ta, tb in zip(sorted_a, sorted_b):
        if ta.task_id != tb.task_id:
            raise ValueError(
                f"Task ID mismatch: model A has task '{ta.task_id}', "
                f"model B has task '{tb.task_id}'"
            )

    # Compute pass@k scores for each model
    scores_a = np.array([pass_at_k(t.n, t.c, k_val) for t in sorted_a])
    scores_b = np.array([pass_at_k(t.n, t.c, k_val) for t in sorted_b])

    # Compute estimates
    estimate_a = float(np.mean(scores_a))
    estimate_b = float(np.mean(scores_b))
    difference = estimate_a - estimate_b

    # Run the chosen statistical test
    method_lower = method.lower()
    if method_lower == "wilcoxon":
        p_value = wilcoxon_test(scores_a, scores_b)
    elif method_lower == "t-test":
        p_value = paired_ttest(scores_a, scores_b)
    elif method_lower == "bootstrap":
        p_value = bootstrap_paired_test(
            scores_a, scores_b, n_resamples=n_resamples, random_state=random_state
        )
    else:
        raise ValueError(
            f"Unknown method '{method}'. Supported methods: 'wilcoxon', 't-test', 'bootstrap'"
        )

    significant = p_value < alpha

    return ComparisonResult(
        estimate_a=estimate_a,
        estimate_b=estimate_b,
        difference=difference,
        p_value=p_value,
        significant=significant,
        alpha=alpha,
        method=method_lower,
        n_tasks=len(sorted_a),
    )
