"""Data containers for evalkit.

All containers are frozen dataclasses — immutable after creation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Any


@dataclass(frozen=True)
class TaskResult:
    """A single evaluation task with boolean correctness samples.

    Parameters
    ----------
    task_id : str
        Unique identifier for this task.
    correct : List[bool]
        Per-sample correctness indicators.  ``n = len(correct)``,
        ``c = sum(correct)``.

    Raises
    ------
    ValueError
        If *correct* is empty or contains non-boolean values.
    """

    task_id: str
    correct: List[bool]

    def __post_init__(self) -> None:
        if not self.correct:
            raise ValueError(f"TaskResult '{self.task_id}': correct must be non-empty")
        if not all(isinstance(v, bool) for v in self.correct):
            raise ValueError(
                f"TaskResult '{self.task_id}': all elements of correct must be bool"
            )

    @property
    def n(self) -> int:
        """Total number of samples."""
        return len(self.correct)

    @property
    def c(self) -> int:
        """Number of correct samples."""
        return sum(self.correct)


@dataclass(frozen=True)
class MetricResult:
    """Structured output of an evaluation computation.

    Every field is present and JSON-serializable so results are
    self-documenting and reproducible.

    Parameters
    ----------
    estimate : float
        Point estimate (e.g. mean pass@k across tasks).
    ci_lower : float
        Lower bound of the confidence interval.
    ci_upper : float
        Upper bound of the confidence interval.
    ci : float
        Confidence level used (e.g. 0.95).
    method : str
        Method used to compute the CI (e.g. ``"percentile_bootstrap"``).
    n_resamples : int
        Number of bootstrap resamples.
    n_tasks : int
        Number of tasks aggregated.
    """

    estimate: float
    ci_lower: float
    ci_upper: float
    ci: float
    method: str
    n_resamples: int
    n_tasks: int

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain dict suitable for JSON serialization."""
        return {
            "estimate": self.estimate,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "ci": self.ci,
            "method": self.method,
            "n_resamples": self.n_resamples,
            "n_tasks": self.n_tasks,
        }


@dataclass(frozen=True)
class ComparisonResult:
    """Structured output of a model comparison significance test.

    Parameters
    ----------
    estimate_a : float
        Point estimate for Model A.
    estimate_b : float
        Point estimate for Model B.
    difference : float
        Point estimate of Model A minus Model B.
    p_value : float
        p-value from the hypothesis test.
    significant : bool
        True if p_value < alpha.
    alpha : float
        The significance level (e.g. 0.05).
    method : str
        Method used for comparison (e.g. "wilcoxon", "t-test", "bootstrap").
    n_tasks : int
        Number of paired tasks compared.
    """

    estimate_a: float
    estimate_b: float
    difference: float
    p_value: float
    significant: bool
    alpha: float
    method: str
    n_tasks: int

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain dict suitable for JSON serialization."""
        return {
            "estimate_a": self.estimate_a,
            "estimate_b": self.estimate_b,
            "difference": self.difference,
            "p_value": self.p_value,
            "significant": self.significant,
            "alpha": self.alpha,
            "method": self.method,
            "n_tasks": self.n_tasks,
        }

