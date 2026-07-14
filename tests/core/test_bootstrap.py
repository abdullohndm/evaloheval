"""Tests for bootstrap confidence intervals."""

import pytest
import numpy as np
from evaloheval.core.bootstrap import bootstrap_ci


class TestDeterminism:
    def test_same_seed_same_result(self):
        values = [0.1, 0.2, 0.3, 0.4, 0.5]
        a = bootstrap_ci(values, random_state=42)
        b = bootstrap_ci(values, random_state=42)
        assert a == b

    def test_different_seed_different_result(self):
        rng = np.random.default_rng(123)
        values = rng.uniform(0, 1, size=50).tolist()
        a = bootstrap_ci(values, random_state=0)
        b = bootstrap_ci(values, random_state=1)
        assert a[0] == b[0]
        assert a[1] != b[1] or a[2] != b[2]


class TestIdenticalValues:
    def test_zero_width_ci(self):
        values = [0.5] * 20
        estimate, ci_lower, ci_upper = bootstrap_ci(values, random_state=0)
        assert estimate == 0.5
        assert ci_lower == 0.5
        assert ci_upper == 0.5


class TestSmallInput:
    def test_single_value(self):
        estimate, ci_lower, ci_upper = bootstrap_ci([0.7], random_state=0)
        assert estimate == 0.7

    def test_two_values(self):
        estimate, ci_lower, ci_upper = bootstrap_ci([0.0, 1.0], random_state=0)
        assert 0.0 <= ci_lower <= estimate <= ci_upper <= 1.0


class TestCIContainsTrueMean:
    def test_known_distribution(self):
        rng = np.random.default_rng(99)
        values = rng.uniform(0.3, 0.7, size=100).tolist()
        _, ci_lower, ci_upper = bootstrap_ci(values, random_state=0)
        true_mean = sum(values) / len(values)
        assert ci_lower <= true_mean <= ci_upper


class TestValidation:
    def test_empty_values(self):
        with pytest.raises(ValueError):
            bootstrap_ci([])

    def test_zero_resamples(self):
        with pytest.raises(ValueError):
            bootstrap_ci([1.0], n_resamples=0)

    def test_invalid_ci(self):
        with pytest.raises(ValueError):
            bootstrap_ci([1.0], ci=1.5)

        with pytest.raises(ValueError):
            bootstrap_ci([1.0], ci=0.0)
