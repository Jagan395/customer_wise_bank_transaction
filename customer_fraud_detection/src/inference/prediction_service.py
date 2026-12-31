"""Scores one incoming transaction with the customer's own selected model and explains the result.

Controlled baseline updates: every event is recorded as a fact (it counts for frequency), but only NORMAL and MODERATE transactions teach the baseline.
HIGH and EXTREME ones wait in quarantine until review(...) says they were legitimate."""
import json, math, threading
import numpy as np, pandas as pd
from ..evaluation.threshold_calibration import level, tail_probability
from ..features.behavioural_features import FEATURES, FEATURE_GROUPS, Txn
from ..features.transaction_features import rarity
from ..utils import config as C
from .customer_model_loader import CustomerModelLoader

CHANNEL = {"UPI": "UPI", "IMPS": "IMPS", "NEFT": "NEFT", "RTGS": "RTGS", "ATM": "ATM", "POS": "POS", "DEBIT CARD": "POS", "CREDIT CARD": "POS", "CARD": "POS", "CASH": "CASH", "CHEQUE": "CHEQUE", "AEPS": "AEPS", "NACH": "NACH", "DBT": "DBT", "OTHER": "OTHER", "INTERNAL": "INTERNAL", "INTERNET BANKING": "OTHER", "MOBILE BANKING": "OTHER"}
MCC = {"GROCERIES": "5411", "FAST FOOD": "5814", "RESTAURANT": "5812", "RETAIL": "5999", "ELECTRONICS": "5732", "PHARMACY": "5912", "FUEL": "5541", "CAB": "4121", "DEPARTMENT STORE": "5311", "PUBLIC TRANSPORT": "4111", "SALON": "7230", "UTILITIES": "4900",
       "TELECOM": "4814", "CLOTHING": "5651", "GAMING": "7995", "WALLET": "6540", "HOME SUPPLIES": "5200", "HOSPITAL": "8062", "MEDICAL": "8062", "LIQUOR": "5921", "GOVERNMENT": "9399", "CINEMA": "7832", "EDUCATION": "8220", "INVESTMENT": "6211", "INSURANCE": "5960", "TRAVEL": "4722", "HOTEL": "7011", "JEWELLERY": "5094"}
RISKY_TEXT = {"amount": "Transaction amount is unusual for this customer", "timing": "Transaction time is unusual for this customer", "frequency": "Recent transaction frequency is unusual", "channel": "Payment channel or pattern is rarely used by this customer", "beneficiary": "Beneficiary or merchant pattern is unusual", "combination": "Several mild deviations occur together"}
LEARN = ("NORMAL", "MODERATE")


class InvalidTransaction(ValueError): pass


def parse(m):
    """Checks the message and converts it to the fields used in training. Times with an offset are converted to Indian time."""
    miss = [k for k in ("customer_id", "transaction_id", "transaction_amount_inr", "transaction_type", "transaction_timestamp") if m.get(k) in (None, "")]
    if miss: raise InvalidTransaction("missing: " + ", ".join(miss))
    try: amount = float(m["transaction_amount_inr"]); ts = pd.Timestamp(m["transaction_timestamp"])
    except (ValueError, TypeError) as e: raise InvalidTransaction(f"bad amount or timestamp: {e}")
    if not (math.isfinite(amount) and amount > 0) or ts is pd.NaT: raise InvalidTransaction("amount must be a positive number and the timestamp valid")
    if ts.tzinfo: ts = (ts.tz_convert("UTC") + pd.Timedelta(hours=5, minutes=30)).tz_localize(None)
    notes = []; kind = str(m["transaction_type"]).upper().replace("_", " ").strip(); ch = CHANNEL.get(kind)
    if ch is None: raise InvalidTransaction(f"unknown transaction_type {m['transaction_type']!r}")
    if "CARD" in kind: notes.append("The training data does not separate debit from credit cards; scored as a card payment.")
    if "BANKING" in kind: notes.append("The training data has no internet or mobile banking channel; scored as OTHER.")
    direction = str(m.get("direction", "DEBIT")).upper()
    if direction not in ("DEBIT", "CREDIT"): raise InvalidTransaction("direction must be DEBIT or CREDIT")
    cat = str(m.get("merchant_category") or "").upper().strip(); mcc = m.get("mcc") or MCC.get(cat)
    if cat and not mcc: notes.append(f"Merchant category {m['merchant_category']!r} is not in the training data and was ignored.")
    party = m.get("counterparty"); ptype = m.get("counterparty_type") or ("merchant" if mcc else "cash" if ch in ("ATM", "CASH", "AEPS") else "individual")
    if not party and ch not in ("ATM", "CASH", "AEPS"): notes.append("No counterparty was sent, so beneficiary novelty could not be checked.")
    return Txn((ts - pd.Timestamp("1970-01-01")).total_seconds(), amount, direction, ch, party or None, ptype, mcc, str(m.get("account_id") or ""), False, None, str(m["transaction_id"])), notes


class PredictionService:
    def __init__(self, algorithm=None, live_dir=None):
        self.loader = CustomerModelLoader(algorithm, live_dir=live_dir); self.lock = threading.RLock()

    def _raw(self, model, pre, X):
        from ..training.model_registry import module
        return module(self.loader.algorithm).score(model, pre.transform(X))

    def predict(self, message, commit=True):
        """commit=False scores without changing anything (what-if)."""
        try: t, notes = parse(message)
        except InvalidTransaction as e: return {"customer_id": message.get("customer_id"), "transaction_id": message.get("transaction_id"), "status": "INVALID", "error": str(e), "recommended_action": "REJECT_MESSAGE"}
        out = {"customer_id": message["customer_id"], "transaction_id": t.id}; c = self.loader.resolve(str(message["customer_id"]))
        if c is None: return {**out, "status": "NO_MODEL", "error": "unknown customer or no trained model; another customer's model is never used", "recommended_action": "REVIEW_WITH_DEFAULT_RULES"}
        with self.lock:
            model, pre, cal, state = self.loader.get(c)
            if not hasattr(state, "seen_ids"): state.seen_ids, state.quarantine = {}, {}
            if t.id in state.seen_ids: return {**state.seen_ids[t.id], "duplicate_message": True}
            if not t.account: t.account = next(iter(state.balance), "") if len(state.balance) == 1 else ""
            if message.get("balance_before_inr") is not None: state.balance[t.account] = float(message["balance_before_inr"])
            if state.last_ts and t.ts < state.last_ts: notes.append("This transaction is older than the latest one on record; frequency features may be slightly off.")
            gap = (t.ts - (state.last_ts or t.ts)) / 86400
            if gap > 60: notes.append(f"The customer's history ends {gap:.0f} days before this transaction; refresh the baseline before relying on the result.")
            f = state.features(t); x = np.array([[f[k] for k in FEATURES]], float); s = float(self._raw(model, pre, x)[0]); p = float(tail_probability(cal, s)); risk = str(level(cal, s)); parts = self._contributions(model, pre, x, s, cal)
            hot = [g for g, v in parts.items() if v >= .15] if risk != "NORMAL" else []; reasons = [RISKY_TEXT[g] for g in hot] + self._context(state, t, f, message)
            if risk != "NORMAL" and not hot: reasons.insert(0, "The overall combination is unusual; no single aspect explains it")
            out.update(status="SCORED", algorithm=C.LABELS[self.loader.algorithm].replace(" ", ""), anomaly_score=round(1 - p, 4), expected_share_of_own_transactions_this_unusual=round(p, 5), risk_level=risk,
                       is_anomaly=list(C.ALERT_RATES).index(risk) >= list(C.ALERT_RATES).index(C.ANOMALY_LEVEL) if risk != "NORMAL" else False, reasons=reasons, contribution_by_aspect=parts, recommended_action=self._action(risk, hot, f), notes=notes)
            if commit: self._record(c, state, t, out, message)
        return out

    def _contributions(self, model, pre, x, s, cal):
        """What-if: reset one aspect to this customer's typical values and see how far the score falls (1 = back to typical)."""
        typical = float(np.interp(.5, np.linspace(0, cal["tail"]["start"], len(cal["grid"])), cal["grid"])); X = np.repeat(x, len(FEATURE_GROUPS), 0)
        for i, names in enumerate(FEATURE_GROUPS.values()):
            for n in names: j = FEATURES.index(n); X[i, j] = pre.fill[j]
        return {g: round(max(0.0, float(v)), 3) for g, v in zip(FEATURE_GROUPS, (s - self._raw(model, pre, X)) / max(s - typical, 1e-9))} if s > typical else {g: 0.0 for g in FEATURE_GROUPS}

    def _context(self, state, t, f, m):
        """Plain facts for the reviewer. They describe the case; they never change the score."""
        a = state.amount[t.direction]; x = math.log10(t.amount)
        r = ["Too few past amounts to compare" if len(a.v) < 20 else f"Amount is the largest {t.direction.lower()} this customer has made" if x > a.v[-1] else f"Amount is larger than {min(99, int(100*(1-a.share_at_or_above(x))))}% of this customer's past {t.direction.lower()}s"]
        r.append("Transaction channel is familiar" if state.channel.get(t.channel, 0) >= max(5, .01 * state.n) else "Transaction channel is new or rare for this customer")
        if t.party: r.append(f"Beneficiary was seen {state.party[t.party][0]} time(s) before" if t.party in state.party else "Beneficiary is new")
        if t.mcc: r.append("Merchant category is familiar" if rarity(state.mcc, t.mcc, state.n_mcc) < 2 else "Merchant category is new or rare for this customer")
        r.append("Transaction time is plausible" if f["hour_rarity"] < .5 else "Few past transactions at this hour")
        for key, seen, name in ((m.get("device_id"), state.devices, "Device"), (m.get("city"), state.places, "City")):
            if key: r.append(f"{name} is recognised" if key in seen else f"{name} is new" if seen else f"{name} cannot be judged: the history contains no {name.lower()} data")
        return r

    @staticmethod
    def _action(risk, hot, f):
        """A suggestion for the bank's process. An amount-only surprise is still flagged, but asks the customer instead of treating it as suspicious."""
        if risk in ("NORMAL", "MODERATE"): return "ALLOW" if risk == "NORMAL" else "MONITOR"
        only_amount = "amount" in hot and not set(hot) - {"amount", "combination"} and f["log_n_30min"] < math.log(4) and f["hour_rarity"] < .5
        return "CONFIRM_WITH_CUSTOMER" if only_amount else "REVIEW" if risk == "HIGH" else "HOLD_AND_REVIEW"

    def _record(self, c, state, t, out, m):
        learn = out["risk_level"] in LEARN; state.commit(t, learn=learn); state.seen_ids[t.id] = out
        while len(state.seen_ids) > 500: state.seen_ids.pop(next(iter(state.seen_ids)))
        if learn: self._places(state, m)
        else: state.quarantine[t.id] = (t, {k: m.get(k) for k in ("device_id", "city")})
        self.loader.save_state(c)

    @staticmethod
    def _places(state, m):
        for k, d in (("device_id", state.devices), ("city", state.places)):
            if m.get(k): d[m[k]] = d.get(m[k], 0) + 1

    def confirm_outcome(self, customer_id, transaction_id, failed=False, balance_after=None):
        """Optional: tell the service the resulting balance once the payment has settled."""
        c = self.loader.resolve(customer_id)
        with self.lock:
            s = self.loader.get(c)[3]
            if balance_after is not None and len(s.balance) <= 1: s.balance = {next(iter(s.balance), ""): float(balance_after)}
            self.loader.save_state(c)

    def review(self, customer_id, transaction_id, legitimate):
        """An analyst's decision. Legitimate: the baseline learns it. Otherwise it is never learned."""
        c = self.loader.resolve(customer_id)
        with self.lock:
            s = self.loader.get(c)[3]; q = getattr(s, "quarantine", {}).pop(transaction_id, None)
            if q is None: return {"transaction_id": transaction_id, "status": "NOT_IN_QUARANTINE"}
            if legitimate: s.learn(q[0]); self._places(s, q[1])
            self.loader.save_state(c); return {"transaction_id": transaction_id, "status": "LEARNED" if legitimate else "DISCARDED"}
