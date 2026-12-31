"""All settings in one place. Paths can be overridden with the environment variable CFD_DATA_DIR."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CUSTOMER_DIR = Path(os.environ.get("CFD_DATA_DIR", ROOT.parent / "customers"))   # the 650 CSV files (never modified)
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS, PLOTS, LOGS, STATES = (ARTIFACTS / n for n in ("reports", "plots", "logs", "states"))
SEED = 42

ALGORITHMS = ("isolation_forest", "autoencoder", "local_outlier_factor", "one_class_svm")
LABELS = {"isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder",
          "local_outlier_factor": "Local Outlier Factor", "one_class_svm": "One-Class SVM"}

# chronological split of the rows that remain after the warm-up
TRAIN_FRACTION, VALIDATION_FRACTION = 0.70, 0.15
WARMUP_ROWS, WARMUP_FRACTION = 100, 0.05      # first rows build the baseline only: with no history everything looks new

# minimum rows per algorithm; customers below this are reported, never dropped silently
MIN_TRAIN = {"isolation_forest": 300, "autoencoder": 500, "local_outlier_factor": 300, "one_class_svm": 300}
MIN_VALIDATION = 80

# share of a customer's own normal transactions expected above each level (operational choice, configurable)
ALERT_RATES = {"MODERATE": 0.03, "HIGH": 0.01, "EXTREME": 0.002}
ANOMALY_LEVEL = "HIGH"                        # is_anomaly is true from this level up

N_DEVELOPMENT_CUSTOMERS = 48                  # used to choose hyperparameters, reported separately afterwards
WORKERS = max(1, min(6, (os.cpu_count() or 2) // 2))

# ranking weights, fixed before any algorithm was compared
RANKING_WEIGHTS = {
    "stress_detection": 25,        # suspicious synthetic combinations flagged at the calibrated threshold
    "context_separation": 15,      # suspicious combinations score above legitimate one-off large purchases
    "alert_rate_control": 20,      # test alert rate close to the rate it was calibrated for
    "score_stability": 10,         # same ranking after refitting on 80% of the training rows
    "alert_consistency": 10,       # same transactions flagged after refitting
    "threshold_robustness": 5,     # alert count changes little when the threshold moves
    "latency": 5, "training_time": 5, "model_size": 5}
