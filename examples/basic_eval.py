"""Basic usage example for evaloheval."""

from evaloheval.schemas.evaluation import TaskResult
from evaloheval.core.aggregation import evaluate_passk

tasks = [
    TaskResult("task_1", [True, False, False, False, False]),
    TaskResult("task_2", [True, True, False, False, False]),
    TaskResult("task_3", [False, False, False, False, False]),
    TaskResult("task_4", [True, True, True, True, True]),
]

result = evaluate_passk(tasks, k=5, random_state=42)
print(result.to_dict())
