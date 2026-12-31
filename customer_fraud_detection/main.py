"""Command line. Examples:
  python main.py inspect                                      data-quality report and features
  python main.py tune      --algorithm isolation_forest       hyperparameter study on development customers
  python main.py train     --algorithm isolation_forest       one algorithm only; the others are not touched
  python main.py train     --algorithm autoencoder --customers customer_0009 customer_0010
  python main.py compare                                      speed test, ranking, winner and ranking report
  python main.py plots                                        all figures
  python main.py predict   --json examples/transaction.json   score one transaction
  python main.py refresh   --customer customer_0009           controlled baseline refresh of the selected model"""
import argparse, json, sys

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("command", choices=["inspect", "tune", "train", "compare", "plots", "predict", "refresh"]); a.add_argument("--algorithm"); a.add_argument("--customers", nargs="*"); a.add_argument("--customer"); a.add_argument("--json"); a.add_argument("--workers", type=int)
    o = a.parse_args(); from src.utils import config as C
    if o.command in ("tune", "train") and o.algorithm not in C.ALGORITHMS: a.error("--algorithm must be one of " + ", ".join(C.ALGORITHMS))
    if o.command == "inspect":
        from src.data.inspect_all import main; main(o.customers, o.workers)
    elif o.command == "tune":
        from src.training.tuning import main; main(o.algorithm, o.workers)
    elif o.command == "train":
        from src.training.customer_trainer import main; main(o.algorithm, o.customers, o.workers)
    elif o.command == "compare":
        from src.evaluation import action_test, algorithm_comparison, drift_test, latency_benchmark, report
        latency_benchmark.main(); algorithm_comparison.main(); drift_test.main(); action_test.main(); report.main()
    elif o.command == "plots":
        from src.visualization.make_all import main; main()
    elif o.command == "predict":
        from src.inference.prediction_service import PredictionService
        print(json.dumps(PredictionService().predict(json.load(open(o.json, encoding="utf-8")), commit=False), indent=2, ensure_ascii=False))
    elif o.command == "refresh":
        from src.training.baseline_updates import refresh; print(json.dumps(refresh(o.customer), indent=2))
