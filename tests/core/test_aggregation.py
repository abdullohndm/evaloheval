"""Tests for the end-to-end aggregation."""

import pytest
from evaloheval.schemas.evaluation import TaskResult, MetricResult
from evaloheval.core.aggregation import evaluate_passk


class TestOutputStructure:
    def test_returns_metric_result(self, sample_tasks):
        result = evaluate_passk(sample_tasks, k=1, random_state=0)
        assert isinstance(result, MetricResult)

    def test_all_fields_present(self, sample_tasks):
        result = evaluate_passk(sample_tasks, k=1, random_state=0)
        d = result.to_dict()
        for key in ("estimate", "ci_lower", "ci_upper", "ci", "method", "n_resamples", "n_tasks"):
            assert key in d

    def test_n_tasks_correct(self, sample_tasks):
        result = evaluate_passk(sample_tasks, k=1, random_state=0)
        assert result.n_tasks == len(sample_tasks)


class TestDeterminism:
    def test_same_seed_same_result(self, sample_tasks):
        a = evaluate_passk(sample_tasks, k=1, random_state=42)
        b = evaluate_passk(sample_tasks, k=1, random_state=42)
        assert a.to_dict() == b.to_dict()


class TestCorrectness:
    def test_all_correct(self):
        tasks = [TaskResult("t1", [True]*3), TaskResult("t2", [True]*3)]
        result = evaluate_passk(tasks, k=1, random_state=0)
        assert result.estimate == 1.0

    def test_all_wrong(self):
        tasks = [TaskResult("t1", [False]*3), TaskResult("t2", [False]*3)]
        result = evaluate_passk(tasks, k=1, random_state=0)
        assert result.estimate == 0.0

    def test_ci_bounds(self, sample_tasks):
        result = evaluate_passk(sample_tasks, k=1, random_state=0)
        assert result.ci_lower <= result.estimate <= result.ci_upper


class TestValidation:
    def test_empty_tasks(self):
        with pytest.raises(ValueError):
            evaluate_passk([], k=1)
