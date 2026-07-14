"""Shared test fixtures for evaloheval."""

import pytest
from evaloheval.schemas.evaluation import TaskResult


@pytest.fixture
def sample_tasks():
    return [
        TaskResult("t1", [True, False, False, False, False]),
        TaskResult("t2", [True, True, False, False, False]),
        TaskResult("t3", [False, False, False, False, False]),
        TaskResult("t4", [True, True, True, True, True]),
    ]
