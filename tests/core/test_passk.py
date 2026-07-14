"""Tests for the pass@k estimator."""

import pytest
from evaloheval.core.passk import pass_at_k


class TestEdgeCases:
    def test_all_wrong(self):
        assert pass_at_k(5, 0, 3) == 0.0

    def test_all_correct(self):
        assert pass_at_k(5, 5, 2) == 1.0

    def test_k_greater_than_n(self):
        result = pass_at_k(3, 1, 10)
        assert 0.0 <= result <= 1.0

    def test_k_equals_n(self):
        result = pass_at_k(5, 1, 5)
        assert result == 1.0


class TestManualCases:
    def test_basic(self):
        assert abs(pass_at_k(10, 3, 1) - 0.3) < 1e-9

    def test_k2(self):
        result = pass_at_k(10, 3, 2)
        expected = 1.0 - (7/10) * (6/9)
        assert abs(result - expected) < 1e-9


class TestValidation:
    def test_n_zero(self):
        with pytest.raises(ValueError):
            pass_at_k(0, 0, 1)

    def test_c_greater_than_n(self):
        with pytest.raises(ValueError):
            pass_at_k(5, 6, 1)

    def test_negative_c(self):
        with pytest.raises(ValueError):
            pass_at_k(5, -1, 1)

    def test_k_zero(self):
        with pytest.raises(ValueError):
            pass_at_k(5, 3, 0)

    def test_negative_k(self):
        with pytest.raises(ValueError):
            pass_at_k(5, 3, -1)
