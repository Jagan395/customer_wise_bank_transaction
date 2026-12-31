import copy, math, unittest
import numpy as np, pandas as pd
from src.data.preprocessor import Preprocessor
from src.data.validator import validate
from src.features.behavioural_features import CustomerState, FEATURES
from src.features.build_dataset import split_labels
from .helpers import DAY, history, matrix


class Features(unittest.TestCase):
    def test_future_never_changes_the_past(self):
        h = history(); a, _ = matrix(h[:300]); g = [t.copy() for t in h]
        for t in g[300:]: t.amount *= 1000; t.party = "other"
        b, _ = matrix(g); np.testing.assert_array_equal(a, b[:300])

    def test_own_outcome_is_not_used(self):
        h = history(200); _, s = matrix(h[:-1]); t = h[-1]; a = s.features(t); b = s.features(t.copy(failed=True, balance_after=-9e9)); self.assertEqual(repr(a), repr(b))

    def test_features_do_not_modify_state(self):
        h = history(200); _, s = matrix(h[:-1]); before = copy.deepcopy(s.__dict__); s.features(h[-1])
        self.assertEqual(before["party"], s.party); self.assertEqual(before["n"], s.n); self.assertEqual(before["hours"], s.hours); self.assertEqual(len(before["recent"]), len(s.recent))

    def test_velocity_windows(self):
        _, s = matrix(history(200)); t = history(200)[-1].copy(ts=s.last_ts + 10 * DAY)
        for gap in (4000, 1000, 200): s.commit(t.copy(ts=t.ts - gap))
        f = s.features(t); self.assertAlmostEqual(f["log_n_5min"], math.log1p(1)); self.assertAlmostEqual(f["log_n_30min"], math.log1p(2)); self.assertAlmostEqual(f["log_gap_minutes"], math.log10(1 + 200 / 60))

    def test_new_party_and_rare_channel(self):
        h = history(); _, s = matrix(h); f = s.features(h[-1].copy(ts=h[-1].ts + 60, party="stranger", channel="RTGS")); self.assertEqual(f["party_new"], 1); self.assertEqual(f["channel_rarity"], 3); self.assertEqual(s.features(h[-1].copy(ts=h[-1].ts + 60))["party_new"], 0)

    def test_facts_without_learning(self):
        h = history(200); _, s = matrix(h); n, k = s.n, len(s.recent); s.commit(h[-1].copy(ts=h[-1].ts + 5, party="stranger"), learn=False); self.assertEqual(s.n, n); self.assertNotIn("stranger", s.party); self.assertGreaterEqual(len(s.recent), k)

    def test_split_is_chronological(self):
        s = split_labels(1000).tolist(); self.assertEqual(sorted(s, key=["warmup", "train", "validation", "test"].index), s); self.assertEqual((s.count("warmup"), s.count("train")), (100, 630))

    def test_preprocessor_uses_training_rows_only(self):
        X, _ = matrix(history()); p = Preprocessor().fit(X[:400]); a = p.transform(X[:400]); p.transform(X[400:] * 100); np.testing.assert_array_equal(a, p.transform(X[:400])); self.assertTrue(np.isfinite(p.transform(np.full((1, len(FEATURES)), np.nan))).all())

    def test_validator_counts_every_problem(self):
        d = pd.DataFrame({"transaction_id": ["a", "a", "b", "c", "d"], "customer_file": "x", "customer_id": "x", "account_id": "1", "timestamp": ["2025-01-02", "2025-01-02", "bad", "2025-01-01", "2025-01-03"], "amount": [1, 1, 1, -5, 7], "direction": "DEBIT", "channel": ["UPI"] * 4 + ["CHARGES"]})
        c, r = validate(d); self.assertEqual((r["repeated_transaction_ids"], r["invalid_timestamps"], r["invalid_amounts"], r["rows_removed_as_invalid"], r["bank_generated_rows_not_scored"]), (1, 1, 1, 3, 1)); self.assertEqual(len(c), 2)
        self.assertIn("amount", validate(d.drop(columns="amount"))[1]["missing_required_columns"])


if __name__ == "__main__": unittest.main()
