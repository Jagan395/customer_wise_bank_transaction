"""Writes the notebooks and, with --run, executes them and stores their output (needs only ipykernel)."""
import json, sys
from pathlib import Path
H = Path(__file__).parent
SETUP = '''import sys, pathlib; ROOT = pathlib.Path.cwd() if (pathlib.Path.cwd() / "src").exists() else pathlib.Path.cwd().parent; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
%matplotlib inline
from src.utils import config as C
from src.data.loader import list_customers, load_raw
from src.data.validator import validate
from src.features.build_dataset import build, load_features, load_stress
from src.features.behavioural_features import FEATURES, FEATURE_GROUPS
CUSTOMERS = ["customer_0009", "customer_0010", "customer_1529"]   # change to list_customers() for all 650'''
DATA = '''reports = pd.DataFrame([{"customer": c, **validate(load_raw(c))[1]} for c in CUSTOMERS]).set_index("customer")
reports[["rows", "usable_rows", "invalid_timestamps", "invalid_amounts", "repeated_transaction_ids", "bank_generated_rows_not_scored", "missing_mcc_pct", "first", "last"]].T'''
FEAT = '''for c in CUSTOMERS: build(c)            # each customer's features come only from that customer's earlier transactions
T = load_features(CUSTOMERS[0]); print(T.split.value_counts().to_dict()); T[["timestamp", "amount"] + FEATURES[:10]].tail()'''


def algo(a, title):
    return f'''# {title}: independent of the other three algorithms
from src.training.customer_trainer import train_customer, main as train_all
from src.training.tuning import selected_params
ALGORITHM = "{a}"; print("settings:", selected_params(ALGORITHM) or "defaults")
results_{a} = pd.DataFrame([train_customer(c, ALGORITHM, save=False) for c in CUSTOMERS]).set_index("customer_file")   # save=False keeps the trained project files untouched
# train_all(ALGORITHM)                 # uncomment to train and save all 650 customers with this algorithm only
results_{a}[["status", "train_seconds", "inference_ms_one", "test_rate_moderate", "test_rate_high", "score_stability", "alert_consistency", "suspicious_flagged", "legitimate_large_flagged"]].T'''


def look(a):
    return f'''from src.training.customer_trainer import fit_customer
from src.training import model_registry as reg
fig, ax = plt.subplots(1, len(CUSTOMERS), figsize=(14, 3), layout="constrained")
for x, c in zip(np.atleast_1d(ax), CUSTOMERS):
    T = load_features(c); X = lambda k: T.loc[T.split == k, FEATURES].values.astype(float); model, pre, cal, _ = fit_customer("{a}", X("train"), X("validation"), selected_params("{a}")); s = reg.module("{a}").score(model, pre.transform(X("test")))
    x.scatter(T.timestamp[T.split == "test"], s, s=8, color="#9dc8f7"); x.axhline(cal["levels"]["HIGH"], color="#191919", ls="--", lw=1); x.set_title(f"{{c}}: test scores, dashed = HIGH"); x.tick_params(axis="x", rotation=30)'''


TUNE = lambda a: f'pd.read_csv(C.REPORTS / "tuning" / "{a}.csv")          # settings tried on development customers, best first'
COMPARE = '''k = pd.read_csv(C.REPORTS / "customer_algorithm_comparison.csv"); cols = ["algorithm", "status", "train_seconds", "inference_ms_one", "test_rate_high", "test_flagged_high", "score_stability", "alert_consistency", "threshold_sensitivity", "model_mb", "weighted_rank", "place"]
k[k.customer_file.isin(CUSTOMERS)].set_index("customer_file")[cols].round(3)      # saved results for all 650 are in this file'''
PICK = '''import json
print(json.dumps(json.loads((C.REPORTS / "selected_algorithm.json").read_text()), indent=1)); pd.read_csv(C.REPORTS / "algorithm_ranking.csv", index_col=0).T.round(3)'''
INFER = '''from src.inference.prediction_service import PredictionService
service = PredictionService(); message = json.loads((ROOT / "examples" / "transaction.json").read_text())
print(json.dumps(service.predict(message, commit=False), indent=2))       # commit=False: score without changing the customer's memory'''
IMG = lambda *f: "from IPython.display import Image, display\nfor f in " + repr(list(f)) + ": display(Image(str(C.PLOTS / f)))"
T = {"isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder", "local_outlier_factor": "Local Outlier Factor", "one_class_svm": "One-Class SVM"}; B = {}
B["00_full_pipeline"] = ["# Full pipeline\nCells 3 to 6 are independent: run cells 1 and 2, then only the algorithm you want.", *sum(([f"## Cell {i}: {n}", c] for i, n, c in (
    (1, "Data loading and validation", SETUP + "\n" + DATA), (2, "Customer-specific feature engineering", FEAT), *((3 + i, t + " training and evaluation", algo(a, t)) for i, (a, t) in enumerate(T.items())), (7, "Side-by-side customer comparison", COMPARE), (8, "Overall algorithm selection", PICK), (9, "Final inference pipeline", INFER))), [])]
B["01_data_exploration"] = ["# Data exploration", SETUP, DATA, 'q = pd.read_csv(C.REPORTS / "data_quality_by_customer.csv", index_col=0); q.describe().T.round(1)', IMG("dataset/01_dataset_overview.png")]
B["02_feature_engineering"] = ["# Feature engineering\nEvery feature is calculated before the transaction is added to the customer's memory, so it cannot see itself or the future.", SETUP, 'pd.Series({g: ", ".join(f) for g, f in FEATURE_GROUPS.items()}).to_frame("features").style.set_properties(**{"white-space": "normal"})', FEAT, 'T.groupby("split")[FEATURES].mean().T.round(2)']
for i, (a, t) in enumerate(T.items(), 3): B[f"0{i}_{a}"] = [f"# {t}\nThis notebook trains only {t}.", SETUP, "for c in CUSTOMERS: build(c)", TUNE(a), algo(a, t), look(a)]
B["07_algorithm_comparison"] = ["# Algorithm comparison\nNo fraud labels exist, so this compares stability, calibration, cost and synthetic stress tests, not fraud accuracy.", SETUP + "\nimport json", COMPARE, PICK, IMG("comparison/06_overall_ranking.png", "comparison/07_stress_tests.png", "comparison/02_flagged_percentage.png")]


def run(cells):
    from jupyter_client.manager import start_new_kernel
    km, kc = start_new_kernel(kernel_name="python3", cwd=str(H)); n = 0; ok = True
    try:
        for c in cells:
            if c["cell_type"] != "code": continue
            n += 1; c["execution_count"] = n; out = c["outputs"]
            def hook(m):
                t, k = m["msg_type"], m["content"]
                if t == "stream": out.append({"output_type": "stream", "name": k["name"], "text": k["text"]})
                elif t in ("display_data", "execute_result"): out.append({"output_type": t, "data": k["data"], "metadata": k["metadata"], **({"execution_count": n} if t == "execute_result" else {})})
                elif t == "error": out.append({"output_type": "error", "ename": k["ename"], "evalue": k["evalue"], "traceback": k["traceback"]})
            r = kc.execute_interactive(c["source"], output_hook=hook, timeout=300)
            if r["content"]["status"] != "ok": ok = False; print("  ERROR", r["content"].get("ename"), r["content"].get("evalue")); break
    finally: kc.stop_channels(); km.shutdown_kernel(now=True)
    return ok


if __name__ == "__main__":
    names = [n for n in B if not sys.argv[2:] or n in sys.argv[2:]]
    for name in names:
        cells = [{"cell_type": "markdown", "metadata": {}, "id": f"c{i}", "source": s} if s.startswith("#") and "\nfrom" not in s else {"cell_type": "code", "metadata": {}, "id": f"c{i}", "execution_count": None, "outputs": [], "source": s} for i, s in enumerate(B[name])]
        ok = run(cells) if "--run" in sys.argv else None; (H / f"{name}.ipynb").write_text(json.dumps({"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}, indent=1), encoding="utf-8"); print(name, "executed without errors" if ok else "FAILED" if ok is False else "written")
