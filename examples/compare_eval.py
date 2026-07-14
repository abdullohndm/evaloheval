"""Example script comparing two models with significance testing."""

from evaloheval import TaskResult, compare

# Let's define evaluation outputs for 8 tasks.
# Each task has n=5 samples generated per problem.
# Model A (Baseline):
model_a_results = [
    TaskResult("task_1", [True, False, False, False, False]),  # c=1
    TaskResult("task_2", [True, True, False, False, False]),   # c=2
    TaskResult("task_3", [False, False, False, False, False]), # c=0
    TaskResult("task_4", [True, True, True, True, True]),      # c=5
    TaskResult("task_5", [True, True, False, False, False]),   # c=2
    TaskResult("task_6", [False, False, False, False, False]), # c=0
    TaskResult("task_7", [True, True, True, False, False]),    # c=3
    TaskResult("task_8", [True, True, False, False, False]),   # c=2
]

# Model B (Fine-tuned / Improved model) - generally higher c values:
model_b_results = [
    TaskResult("task_1", [True, True, False, False, False]),   # c=2 (better)
    TaskResult("task_2", [True, True, True, False, False]),    # c=3 (better)
    TaskResult("task_3", [True, False, False, False, False]),  # c=1 (better)
    TaskResult("task_4", [True, True, True, True, True]),      # c=5 (same)
    TaskResult("task_5", [True, True, True, True, False]),     # c=4 (better)
    TaskResult("task_6", [True, False, False, False, False]),  # c=1 (better)
    TaskResult("task_7", [True, True, True, True, False]),     # c=4 (better)
    TaskResult("task_8", [True, True, True, False, False]),    # c=3 (better)
]

print("=== Model Comparison Evaluation (k=2) ===")

# 1. Wilcoxon signed-rank test (Default)
res_wilcoxon = compare(model_a_results, model_b_results, k=2, method="wilcoxon")
print("\n[Method: Wilcoxon Signed-Rank Test]")
print(f"Model A (Baseline) mean pass@2: {res_wilcoxon.estimate_a:.4f}")
print(f"Model B (Fine-tuned) mean pass@2: {res_wilcoxon.estimate_b:.4f}")
print(f"Mean Difference (A - B)       : {res_wilcoxon.difference:.4f}")
print(f"p-value                       : {res_wilcoxon.p_value:.4f}")
print(f"Statistically Significant?     : {res_wilcoxon.significant} (alpha={res_wilcoxon.alpha})")

# 2. Paired t-test
res_ttest = compare(model_a_results, model_b_results, k=2, method="t-test")
print("\n[Method: Paired t-test]")
print(f"p-value                       : {res_ttest.p_value:.4f}")
print(f"Statistically Significant?     : {res_ttest.significant}")

# 3. Paired Bootstrap hypothesis test
res_bootstrap = compare(
    model_a_results,
    model_b_results,
    k=2,
    method="bootstrap",
    n_resamples=10_000,
    random_state=42,
)
print("\n[Method: Paired Bootstrap Permutation Test]")
print(f"p-value                       : {res_bootstrap.p_value:.4f}")
print(f"Statistically Significant?     : {res_bootstrap.significant}")
