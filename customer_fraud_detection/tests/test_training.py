import importlib, os, subprocess, sys, tempfile, unittest
import numpy as np
from src.evaluation.threshold_calibration import calibrate, level, tail_probability
from src.models.autoencoder import Autoencoder, DEFAULTS
from src.training.customer_trainer import fit_customer
from src.utils import config as C
from .helpers import history, matrix

X, STATE = matrix(history(900)); X = X[100:]
FAST = {"autoencoder": {"epochs": 40}, "isolation_forest": {"n_estimators": 50}}


class Training(unittest.TestCase):
    def test_each_algorithm_trains_scores_and_reloads(self):
        for a in C.ALGORITHMS:
            with self.subTest(a), tempfile.TemporaryDirectory() as d:
                m = importlib.import_module(f"src.models.{a}"); model, pre, cal, _ = fit_customer(a, X[:600], X[600:], FAST.get(a)); s = m.score(model, pre.transform(X[600:])); f = os.path.join(d, "m.joblib"); m.save(model, f); np.testing.assert_allclose(s, m.score(m.load(f), pre.transform(X[600:]))); self.assertTrue(np.isfinite(s).all())
                L = cal["levels"]; self.assertLess(L["MODERATE"], L["HIGH"]); self.assertLess(L["HIGH"], L["EXTREME"])

    def test_obvious_outlier_scores_above_normal(self):
        t = history(900)[-1]; f = STATE.features(t.copy(ts=t.ts - t.ts % 86400 + 86400 + 3 * 3600, amount=400000, party="stranger", party_type="individual", channel="RTGS", mcc=None)); o = np.array([[f[k] for k in f]])
        for a in C.ALGORITHMS:
            with self.subTest(a): m = importlib.import_module(f"src.models.{a}"); model, pre, cal, _ = fit_customer(a, X[:600], X[600:], FAST.get(a)); self.assertIn(level(cal, m.score(model, pre.transform(o)))[0], ("HIGH", "EXTREME"))

    def test_same_seed_same_result(self):
        for a in C.ALGORITHMS:
            with self.subTest(a): m = importlib.import_module(f"src.models.{a}"); r = [m.score(z[0], z[1].transform(X[600:])) for z in (fit_customer(a, X[:600], X[600:], FAST.get(a)) for _ in range(2))]; np.testing.assert_array_equal(*r)

    def test_algorithms_are_independent(self):
        """Importing one algorithm must not load any of the others."""
        for a in C.ALGORITHMS:
            code = f"import sys, src.models.{a}; print([m for m in sys.modules if m.startswith('src.models.')])"; o = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=C.ROOT); self.assertEqual(o.stdout.strip(), f"['src.models.{a}']", o.stderr)

    def test_autoencoder_gradients(self):
        r = np.random.default_rng(0); A = r.normal(size=(5, 6)); m = Autoencoder(6, {**DEFAULTS, "hidden": 5, "latent": 2}, 0); G = m.gradients(A, A); loss = lambda: ((m.forward(A)[-1] - A) ** 2).mean()
        for i in range(4):
            for P, g in ((m.W[i], G[i][0]), (m.b[i], G[i][1])):
                k = np.unravel_index(P.size // 2, P.shape); e = 1e-6; P[k] += e; up = loss(); P[k] -= 2 * e; dn = loss(); P[k] += e; self.assertAlmostEqual((up - dn) / (2 * e), g[k], places=6)

    def test_calibration_hits_its_target(self):
        r = np.random.default_rng(1); cal = calibrate(r.normal(size=2000), r.normal(size=2000)); s = r.normal(size=200000); self.assertAlmostEqual((s >= cal["levels"]["HIGH"]).mean(), .01, delta=.005); p = tail_probability(cal, np.sort(s)); self.assertTrue((np.diff(p) <= 1e-12).all()); self.assertAlmostEqual(float(tail_probability(cal, cal["levels"]["HIGH"])), .01, places=6)


if __name__ == "__main__": unittest.main()
