"""Uses the trained artifacts of one real customer file; skipped when nothing has been trained yet."""
import json, tempfile, unittest
from pathlib import Path
import numpy as np
from src.features.build_dataset import load_features
from src.inference.prediction_service import PredictionService, parse
from src.training.model_registry import selected_algorithm
from src.utils import config as C

CUST = "customer_0009"
MSG = {"customer_id": CUST, "transaction_id": "X1", "transaction_amount_inr": 120, "transaction_type": "UPI", "transaction_timestamp": "2026-04-01T13:30:00+05:30", "counterparty": "TEST SHOP", "merchant_category": "Groceries"}


@unittest.skipUnless(selected_algorithm() and (C.STATES / f"{CUST}.pkl").exists(), "no trained artifacts")
class Inference(unittest.TestCase):
    def setUp(self): self.tmp = tempfile.TemporaryDirectory(); self.s = PredictionService(live_dir=Path(self.tmp.name)); self.addCleanup(self.tmp.cleanup)
    def state(self): return self.s.loader.get(CUST)[3]
    def odd(self, **k): return {**MSG, "transaction_id": "X9", "transaction_amount_inr": 400000, "transaction_timestamp": "2026-04-02T03:10:00+05:30", "counterparty": "stranger@upi", "merchant_category": None, "transaction_type": "RTGS", **k}

    def test_structure_and_learning(self):
        n = self.state().n; r = self.s.predict(MSG); self.assertEqual(r["status"], "SCORED"); self.assertIn(r["risk_level"], ("NORMAL", "MODERATE")); self.assertEqual(self.state().n, n + 1); json.dumps(r)

    def test_unusual_is_quarantined_until_reviewed(self):
        n = self.state().n; r = self.s.predict(self.odd()); self.assertTrue(r["is_anomaly"], r); self.assertEqual(self.state().n, n); self.assertNotIn("stranger@upi", self.state().party)
        self.assertEqual(self.s.review(CUST, "X9", True)["status"], "LEARNED"); self.assertEqual(self.state().n, n + 1); self.assertEqual(self.s.review(CUST, "X9", True)["status"], "NOT_IN_QUARANTINE")

    def test_rejected_is_never_learned(self):
        n = self.state().n; self.s.predict(self.odd()); self.assertEqual(self.s.review(CUST, "X9", False)["status"], "DISCARDED"); self.assertEqual(self.state().n, n)

    def test_repeat_message_counts_once(self):
        self.s.predict(MSG); n = self.state().n; self.assertTrue(self.s.predict(MSG)["duplicate_message"]); self.assertEqual(self.state().n, n)

    def test_what_if_changes_nothing(self):
        n, k = self.state().n, len(self.state().recent); self.s.predict(MSG, commit=False); self.assertEqual((self.state().n, len(self.state().recent)), (n, k))

    def test_state_survives_restart(self):
        self.s.predict(MSG); n = self.state().n; self.assertEqual(PredictionService(live_dir=Path(self.tmp.name)).loader.get(CUST)[3].n, n)

    def test_unknown_and_invalid(self):
        self.assertEqual(self.s.predict({**MSG, "customer_id": "nobody"})["status"], "NO_MODEL"); self.assertEqual(self.s.predict({**MSG, "customer_id": "../../x"})["status"], "NO_MODEL")
        for k, v in (("transaction_amount_inr", -5), ("transaction_amount_inr", "abc"), ("transaction_timestamp", "x"), ("transaction_type", "??"), ("transaction_id", None)): self.assertEqual(self.s.predict({**MSG, k: v})["status"], "INVALID", (k, v))

    def test_time_zone(self): self.assertEqual(parse(MSG)[0].ts, parse({**MSG, "transaction_timestamp": "2026-04-01T08:00:00Z"})[0].ts)

    def test_missing_device_history_is_admitted(self): self.assertTrue(any("cannot be judged" in x for x in self.s.predict({**MSG, "device_id": "D1"}, commit=False)["reasons"]))

    def test_same_features_as_training(self):
        """Replaying the raw file through the live code gives exactly the stored training features."""
        from src.data.loader import load_raw; from src.data.validator import validate; from src.features.build_dataset import replay, rows_to_txns; from src.features.behavioural_features import FEATURES
        d, _ = validate(load_raw(CUST)); _, F, _ = replay(rows_to_txns(d), d.scorable); a = np.array([[f[k] for k in FEATURES] for f in F], "float32"); np.testing.assert_array_equal(a, load_features(CUST)[FEATURES].values)


if __name__ == "__main__": unittest.main()
