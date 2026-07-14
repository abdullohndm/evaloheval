"""Tests for model comparison and statistical significance testing."""

import pytest
import numpy as np
from evaloheval.schemas.evaluation import TaskResult, ComparisonResult
from evaloheval.core.aggregation import compare


@pytest.fixture
def model_a_tasks():
    return [
        TaskResult("task_1", [True, False, False]),
        TaskResult("task_2", [True, True, False]),
        TaskResult("task_3", [False, False, False]),
        TaskResult("task_4", [True, True, True]),
    ]


@pytest.fixture
def model_b_tasks():
    # Slightly different scores for Model B
    return [
        TaskResult("task_1", [True, True, False]),
        TaskResult("task_2", [True, True, True]),
        TaskResult("task_3", [True, False, False]),
        TaskResult("task_4", [True, True, True]),
    ]


class TestValidation:
    def test_empty_tasks(self, model_a_tasks):
        with pytest.raises(ValueError, match="must be non-empty"):
            compare([], model_a_tasks, k=1)
        with pytest.raises(ValueError, match="must be non-empty"):
            compare(model_a_tasks, [], k=1)

    def test_length_mismatch(self, model_a_tasks):
        mismatched = model_a_tasks[:-1]
        with pytest.raises(ValueError, match="Mismatched number of tasks"):
            compare(model_a_tasks, mismatched, k=1)

    def test_task_id_mismatch(self):
        a = [TaskResult("task_1", [True]), TaskResult("task_2", [True])]
        b = [TaskResult("task_1", [True]), TaskResult("task_3", [True])]
        with pytest.raises(ValueError, match="Task ID mismatch"):
            compare(a, b, k=1)

    def test_invalid_method(self, model_a_tasks):
        with pytest.raises(ValueError, match="Unknown method"):
            compare(model_a_tasks, model_a_tasks, k=1, method="invalid_test")


class TestAlignment:
    def test_automatic_alignment(self):
        # Tasks out of order
        a = [
            TaskResult("task_2", [True, False]),
            TaskResult("task_1", [True, True]),
        ]
        b = [
            TaskResult("task_1", [False, False]),
            TaskResult("task_2", [True, False]),
        ]
        # If aligned correctly:
        # task_1: A is 1.0, B is 0.0 (A > B)
        # task_2: A is 0.75 (at k=2: 1.0), B is 0.75 (at k=2: 1.0) (A == B)
        # Difference at k=1: A mean = 0.75, B mean = 0.25 -> diff = 0.5
        res = compare(a, b, k=1, method="t-test")
        assert res.estimate_a == 0.75
        assert res.estimate_b == 0.25
        assert res.difference == 0.5


class TestIdenticalModels:
    def test_identical_performance_p_value(self, model_a_tasks):
        for method in ["wilcoxon", "t-test", "bootstrap"]:
            res = compare(
                model_a_tasks,
                model_a_tasks,
                k=1,
                method=method,
                random_state=42,
            )
            assert res.p_value == 1.0
            assert not res.significant
            assert res.difference == 0.0
            assert res.estimate_a == res.estimate_b


class TestSignificanceResults:
    def test_comparison_structure(self, model_a_tasks, model_b_tasks):
        res = compare(model_a_tasks, model_b_tasks, k=1, method="t-test")
        assert isinstance(res, ComparisonResult)
        d = res.to_dict()
        expected_keys = {
            "estimate_a",
            "estimate_b",
            "difference",
            "p_value",
            "significant",
            "alpha",
            "method",
            "n_tasks",
        }
        assert set(d.keys()) == expected_keys

    def test_determinism_bootstrap(self, model_a_tasks, model_b_tasks):
        r1 = compare(
            model_a_tasks,
            model_b_tasks,
            k=1,
            method="bootstrap",
            random_state=42,
        )
        r2 = compare(
            model_a_tasks,
            model_b_tasks,
            k=1,
            method="bootstrap",
            random_state=42,
        )
        assert r1.p_value == r2.p_value

    def test_significance_detection(self):
        # Create models with large performance gap
        # Model A always correct, Model B always wrong
        a = [TaskResult(f"t_{i}", [True, True]) for i in range(20)]
        b = [TaskResult(f"t_{i}", [False, False]) for i in range(20)]
        
        for method in ["wilcoxon", "t-test", "bootstrap"]:
            res = compare(a, b, k=1, method=method, random_state=42)
            assert res.difference == 1.0
            assert res.significant
            assert res.p_value < 0.05
