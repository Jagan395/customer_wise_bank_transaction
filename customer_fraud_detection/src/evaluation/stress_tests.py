"""Hypothetical transactions placed inside the untouched test period. They are SYNTHETIC checks of sensitivity, not fraud cases.
Written before any model was compared, and never used for tuning.

'suspicious' scenarios combine several deviations; 'legitimate' ones are large but otherwise ordinary."""
import math
from ..features.temporal_features import DAY

SCENARIOS = {
    "takeover_large_night_burst": "suspicious", "rapid_small_payments_new_parties": "suspicious", "balance_drain_new_party": "suspicious",
    "unused_channel_new_party": "suspicious", "usual_amount_rare_hour_new_party": "suspicious_subtle",
    "large_purchase_new_shop": "legitimate", "large_payment_known_party": "legitimate"}
CHANNELS = ("RTGS", "NEFT", "IMPS", "ATM", "AEPS", "CHEQUE", "POS", "UPI")


def make(state, base, rng):
    """Returns {scenario: (transaction, extra earlier events)} using only what the state knew at that moment."""
    side = state.amount["DEBIT"]; med, scale = side.median(), side.scale(); usual = base.amount
    large = round(10 ** min(max(med + 3.5 * scale, side.q(0.98)) + rng.uniform(0, 0.3), 6.3), 2)          # beyond ~98% of this customer's own debits
    main = max((v, c) for (c, d, _), v in state.pattern.items() if d == "DEBIT")[1]
    night = min(range(0, 5), key=lambda h: state.hours[h]); t_night = (base.ts // DAY + 1) * DAY + night * 3600 + rng.uniform(0, 3599)
    rare_ch = min(CHANNELS, key=lambda c: state.channel.get(c, 0)); bal = state.balance.get(base.account)
    possible = True
    if bal is not None and large > .9 * bal: large, possible = round(max(.9 * bal, 1), 2), .9 * bal > 10 ** side.q(0.95)      # a bank would decline more than the balance
    known = [p for p, v in state.party.items() if v[0] >= 5]; new = lambda i: f"__stress_{i}"
    B = lambda **k: base.copy(direction="DEBIT", failed=False, balance_after=None, **k)
    burst = lambda ts, n, amt, gap: [(ts - (n - i) * gap, amt, 1, 0) for i in range(n)]
    s = {"takeover_large_night_burst": (B(ts=t_night, amount=large, channel=main, party=new(1), party_type="individual", mcc=None), burst(t_night, 4, large * .6, 60)),
         "rapid_small_payments_new_parties": (B(channel=main, party=new(2), party_type="individual", mcc=None, amount=usual), burst(base.ts, 8, usual, 45)),
         "unused_channel_new_party": (B(channel=rare_ch, party=new(4), party_type="individual", mcc=None, amount=round(10 ** min(med + 2 * scale, 6), 2)), []),
         "usual_amount_rare_hour_new_party": (B(ts=t_night, channel=main, party=new(5), party_type="individual", mcc=None, amount=usual), []),
         "large_purchase_new_shop": (B(channel=main, party=new(6), party_type="merchant", mcc="5732", amount=large), [])}
    if not possible: s = {k: v for k, v in s.items() if not k.startswith(("takeover", "large"))}
    if bal and bal > 1.2 * 10 ** med: s["balance_drain_new_party"] = (B(channel=main, party=new(3), party_type="individual", mcc=None, amount=round(bal * .95, 2)), [])
    if known and possible: s["large_payment_known_party"] = (B(channel=main, party=known[int(rng.integers(len(known)))], amount=large), [])
    return s
