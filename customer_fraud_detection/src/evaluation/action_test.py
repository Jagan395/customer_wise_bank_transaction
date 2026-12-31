"""Which action does the service suggest for legitimate and suspicious stress cases, and for real test transactions? Synthetic apart from the last group."""
import numpy as np, pandas as pd
from ..data.loader import list_customers
from ..features.behavioural_features import FEATURES
from ..features.build_dataset import load_features, load_stress
from ..inference.prediction_service import PredictionService
from ..utils import config as C, parallel
from .threshold_calibration import level


def one(customer):
    s = PredictionService(); model, pre, cal, _ = s.loader.get(customer); T = load_features(customer, "test"); S = pd.concat([load_stress(customer), T.assign(scenario="real_test_rows", kind="real")], ignore_index=True); X = S[FEATURES].values.astype(float); sc = s._raw(model, pre, X); L = level(cal, sc); out = []
    for i, r in enumerate(L):
        hot = [g for g, v in s._contributions(model, pre, X[i:i + 1], sc[i], cal).items() if v >= .15] if r in ("HIGH", "EXTREME") else []
        out.append(s._action(r, hot, dict(zip(FEATURES, X[i]))))
    return pd.DataFrame({"scenario": S.scenario, "action": out}).value_counts().reset_index().assign(customer=customer)


def main(n=60):
    ok, bad = parallel.run(one, np.random.default_rng(C.SEED + 3).choice(list_customers(), n, replace=False).tolist()); assert not bad, bad
    t = pd.concat(ok.values()).pivot_table(index="scenario", columns="action", values="count", aggfunc="sum", fill_value=0); t = t.div(t.sum(axis=1), axis=0).round(4); t.to_csv(C.REPORTS / "suggested_actions.csv"); print((100 * t).round(1).to_string()); return t


if __name__ == "__main__": main()
