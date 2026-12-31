"""Clean speed test: one process, one thread, nothing else running. Also measures peak training memory."""
import json, time, tracemalloc
import numpy as np
from ..features.behavioural_features import FEATURES
from ..features.build_dataset import load_features
from ..training import model_registry as reg
from ..training.tuning import development_customers, selected_params
from ..utils import config as C


def main(n=16):
    from threadpoolctl import threadpool_limits
    out = {}
    with threadpool_limits(1):
        for a in C.ALGORITHMS:
            m = reg.module(a); one, fit, mem = [], [], []
            for c in development_customers()[:n]:
                T = load_features(c); X = T[FEATURES].values.astype(float); tr = X[(T.split == "train").values]; te = X[(T.split == "test").values]; model, pre, _ = reg.load(a, c)
                for i in range(40): t = time.perf_counter(); m.score(model, pre.transform(te[i][None])); one.append(time.perf_counter() - t)
                Z = pre.transform(tr); t = time.perf_counter(); m.train(Z, selected_params(a)); fit.append(time.perf_counter() - t)
            tracemalloc.start(); m.train(Z, selected_params(a)); mem = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
            out[a] = {"one_ms": 1e3 * float(np.median(one)), "one_ms_p99": 1e3 * float(np.quantile(one, .99)), "train_s": float(np.median(fit)), "peak_python_memory_training_mb": round(mem, 1)}
    (C.REPORTS / "latency_benchmark.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); return out


if __name__ == "__main__": main()
