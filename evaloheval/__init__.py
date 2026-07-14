"""evaloheval — Minimal research-grade evaluation library."""

from evaloheval.schemas.evaluation import TaskResult, MetricResult, ComparisonResult
from evaloheval.core.passk import pass_at_k
from evaloheval.core.bootstrap import bootstrap_ci
from evaloheval.core.aggregation import evaluate_passk, compare

__all__ = [
    "TaskResult",
    "MetricResult",
    "ComparisonResult",
    "pass_at_k",
    "bootstrap_ci",
    "evaluate_passk",
    "compare",
]
