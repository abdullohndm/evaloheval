"""Full validation suite for the pass@k evaluation pipeline."""

import numpy as np
import pytest

from evaloheval.core.bootstrap import bootstrap_ci
from evaloheval.core.passk import pass_at_k
from evaloheval.core.aggregation import evaluate_passk
from evaloheval.schemas.evaluation import TaskResult


# =========================
# 1. pass_at_k Tests
# =========================


def test_pass_at_k_edge_cases():
    assert pass_at_k(10, 0, 5) == 0.0
    assert pass_at_k(10, 10, 5) == 1.0


def test_pass_at_k_k_greater_than_n():
    assert pass_at_k(5, 2, 10) == pass_at_k(5, 2, 5)


def test_pass_at_k_manual_cases():
    # n=3, c=1
    assert abs(pass_at_k(3, 1, 1) - (1 / 3)) < 1e-9
    # n=3, c=1, k=2 -> 2/3
    assert abs(pass_at_k(3, 1, 2) - (2 / 3)) < 1e-9


def test_pass_at_k_monotonicity():
    p1 = pass_at_k(10, 3, 1)
    p2 = pass_at_k(10, 3, 3)
    p3 = pass_at_k(10, 3, 5)
    assert p1 <= p2 <= p3


def test_pass_at_k_bounds():
    p = pass_at_k(20, 5, 10)
    assert 0.0 <= p <= 1.0


def test_pass_at_k_invalid_inputs():
    with pytest.raises(ValueError):
        pass_at_k(0, 0, 1)
    with pytest.raises(ValueError):
        pass_at_k(5, -1, 1)
    with pytest.raises(ValueError):
        pass_at_k(5, 6, 1)
    with pytest.raises(ValueError):
        pass_at_k(5, 2, 0)


# =========================
# 2. bootstrap_ci Tests
# =========================


def test_bootstrap_deterministic():
    values = np.array([0.1, 0.2, 0.3, 0.4])
    r1 = bootstrap_ci(values, np.mean, 1000, 0.95, random_state=42)
    r2 = bootstrap_ci(values, np.mean, 1000, 0.95, random_state=42)
    assert all(np.isclose(a, b) for a, b in zip(r1, r2))


def test_bootstrap_zero_variance():
    values = np.array([0.5, 0.5, 0.5, 0.5])
    estimate, lower, upper = bootstrap_ci(values, np.mean, 1000, 0.95, 42)
    assert estimate == 0.5
    assert lower == upper == 0.5


def test_bootstrap_contains_estimate():
    values = np.array([0.1, 0.2, 0.3, 0.4])
    estimate, lower, upper = bootstrap_ci(values, np.mean, 1000, 0.95, 42)
    assert lower <= estimate <= upper


def test_bootstrap_single_value():
    values = np.array([0.7])
    estimate, lower, upper = bootstrap_ci(values, np.mean, 1000, 0.95, 42)
    assert estimate == 0.7
    assert lower == upper == 0.7


def test_bootstrap_invalid_inputs():
    with pytest.raises(ValueError):
        bootstrap_ci([], np.mean, 1000, 0.95, 42)
    with pytest.raises(ValueError):
        bootstrap_ci(np.array([1, 2]), np.mean, 0, 0.95, 42)
    with pytest.raises(ValueError):
        bootstrap_ci(np.array([1, 2]), np.mean, 1000, 1.5, 42)


def test_bootstrap_ci_width_reduces_with_more_data():
    rng = np.random.default_rng(42)
    small = rng.random(10)
    large = rng.random(1000)
    _, l1, u1 = bootstrap_ci(small, np.mean, 1000, 0.95, 42)
    _, l2, u2 = bootstrap_ci(large, np.mean, 1000, 0.95, 42)
    assert (u2 - l2) < (u1 - l1)


# =========================
# 3. TaskResult Validation
# =========================


def test_task_result_invalid():
    with pytest.raises(ValueError):
        TaskResult(task_id="t1", correct=[True, None])
    with pytest.raises(ValueError):
        TaskResult(task_id="t1", correct="not a list")


# =========================
# 4. evaluate_passk Tests
# =========================


def sample_tasks():
    return [
        TaskResult(task_id="t1", correct=[True, False, False]),
        TaskResult(task_id="t2", correct=[True, True, False]),
    ]


def test_evaluate_structure():
    result = evaluate_passk(sample_tasks(), k=2, random_state=42).to_dict()
    expected_keys = {
        "estimate",
        "ci_lower",
        "ci_upper",
        "ci",
        "method",
        "n_resamples",
        "n_tasks",
    }
    assert set(result.keys()) == expected_keys


def test_evaluate_deterministic():
    r1 = evaluate_passk(sample_tasks(), k=2, random_state=42).to_dict()
    r2 = evaluate_passk(sample_tasks(), k=2, random_state=42).to_dict()
    assert r1 == r2


def test_evaluate_multik_structure():
    result = evaluate_passk(sample_tasks(), k=[1, 2, 3], random_state=42)
    assert set(result.keys()) == {"pass@1", "pass@2", "pass@3"}
    for metric in result.values():
        d = metric.to_dict()
        assert set(d.keys()) == {
            "estimate",
            "ci_lower",
            "ci_upper",
            "ci",
            "method",
            "n_resamples",
            "n_tasks",
        }


def test_evaluate_single_and_multik_consistency():
    single = evaluate_passk(sample_tasks(), k=2, random_state=42).to_dict()
    multi = evaluate_passk(sample_tasks(), k=[2], random_state=42)["pass@2"].to_dict()
    assert single == multi


def test_evaluate_multik_deterministic():
    r1 = evaluate_passk(sample_tasks(), k=[1, 2, 3], random_state=42)
    r2 = evaluate_passk(sample_tasks(), k=[1, 2, 3], random_state=42)
    assert {k: v.to_dict() for k, v in r1.items()} == {
        k: v.to_dict() for k, v in r2.items()
    }


def test_evaluate_multik_monotonicity():
    result = evaluate_passk(sample_tasks(), k=[1, 2, 3], random_state=42)
    p1 = result["pass@1"].estimate
    p2 = result["pass@2"].estimate
    p3 = result["pass@3"].estimate
    assert p1 <= p2 <= p3


def test_evaluate_multik_invalid_inputs():
    with pytest.raises(ValueError):
        evaluate_passk(sample_tasks(), k=0)
    with pytest.raises(ValueError):
        evaluate_passk(sample_tasks(), k=[])
    with pytest.raises(ValueError):
        evaluate_passk(sample_tasks(), k=[1, 0])
    with pytest.raises(ValueError):
        evaluate_passk(sample_tasks(), k=[1, 1])
    with pytest.raises(ValueError):
        evaluate_passk(sample_tasks(), k=[1, 2.5])


def test_evaluate_correct_mean():
    # task 1: 2/3
    # task 2: 1.0
    expected_mean = ((2 / 3) + 1.0) / 2
    result = evaluate_passk(sample_tasks(), k=2, n_resamples=1000, random_state=42)
    assert abs(result.estimate - expected_mean) < 1e-6


def test_evaluate_n_tasks():
    result = evaluate_passk(sample_tasks(), k=2, random_state=42)
    assert result.n_tasks == 2


def test_evaluate_bounds():
    result = evaluate_passk(sample_tasks(), k=2, random_state=42)
    assert 0.0 <= result.estimate <= 1.0
    assert result.ci_lower <= result.ci_upper


def test_evaluate_invalid_inputs():
    with pytest.raises(ValueError):
        evaluate_passk([], k=2)
    with pytest.raises(ValueError):
        evaluate_passk([TaskResult(task_id="t1", correct=[])], k=2)
    with pytest.raises(ValueError):
        evaluate_passk([TaskResult(task_id="t1", correct=[1, 0])], k=2)


# no NaNs should be emitted for valid inputs
def test_no_nan_outputs():
    result = evaluate_passk(sample_tasks(), k=2, random_state=42)
    assert not np.isnan(result.estimate)
    assert not np.isnan(result.ci_lower)
    assert not np.isnan(result.ci_upper)


def test_no_nan_outputs_multik():
    result = evaluate_passk(sample_tasks(), k=[1, 2, 3], random_state=42)
    for metric in result.values():
        assert not np.isnan(metric.estimate)
        assert not np.isnan(metric.ci_lower)
        assert not np.isnan(metric.ci_upper)


# =========================
# 5. Manual Sanity Check
# =========================


def test_manual_sanity():
    tasks = sample_tasks()
    result = evaluate_passk(tasks, k=2, n_resamples=1000, random_state=42)
    expected_mean = ((2 / 3) + 1.0) / 2
    assert abs(result.estimate - expected_mean) < 1e-6
    assert result.ci_lower <= result.estimate <= result.ci_upper
