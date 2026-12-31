"""python -m src.evaluation : speed benchmark, comparison, attack experiments and the ranking report."""
from . import action_test, algorithm_comparison, drift_test, latency_benchmark, report
if __name__ == "__main__": latency_benchmark.main(); algorithm_comparison.main(); drift_test.main(); action_test.main(); report.main()
