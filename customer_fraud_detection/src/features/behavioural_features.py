"""One customer's behavioural memory. The SAME code builds training features and live features, so they cannot differ.

Rule that prevents leakage: call features(txn) first, commit(txn) afterwards.
Facts (recent activity, balances, last time) are always recorded; the learned baseline only changes when learn=True."""
import math
from collections import deque
from .temporal_features import DAY, clock, hour_rarity, velocity
from .transaction_features import RobustBaseline, rarity

FEATURE_GROUPS = {
    "amount": ["log_amount", "amount_z", "amount_rank_tail", "amount_z_in_channel", "recent_amount_shift", "amount_vs_party", "spend_24h_z", "share_of_balance"],
    "timing": ["hour_sin", "hour_cos", "hour_rarity", "weekday_rarity", "is_weekend"],
    "frequency": ["log_gap_minutes", "log_n_5min", "log_n_30min", "count_24h_z", "week_activity", "failed_24h"],
    "channel": ["channel_rarity", "pattern_rarity", "is_credit"],
    "beneficiary": ["party_new", "party_familiarity", "party_days_since", "party_missing", "party_type_rarity", "new_parties_24h", "merchant_category_rarity"],
    "combination": ["large_x_new_party", "large_x_rare_pattern", "large_x_rare_hour", "burst_x_new_party"]}
FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]
CONTEXT_ONLY = ["month"]       # kept in the table but not modelled: two years give at most two examples of each month


class Txn:
    """The facts known when a transaction arrives. Its final status and resulting balance are NOT used for its own score."""
    __slots__ = ("ts", "amount", "direction", "channel", "party", "party_type", "mcc", "account", "failed", "balance_after", "id")

    def __init__(self, ts, amount, direction="DEBIT", channel="UPI", party=None, party_type="individual", mcc=None, account="", failed=False, balance_after=None, id=""):
        self.ts, self.amount, self.direction, self.channel, self.party, self.party_type = ts, amount, direction, channel, party, party_type
        self.mcc, self.account, self.failed, self.balance_after, self.id = mcc, account, failed, balance_after, id

    def copy(self, **k):
        t = Txn(*(getattr(self, s) for s in self.__slots__))
        for a, b in k.items(): setattr(t, a, b)
        return t


class CustomerState:
    def __init__(self, customer):
        self.customer = customer; self.n = 0
        self.amount = {"DEBIT": RobustBaseline(), "CREDIT": RobustBaseline()}; self.by_channel = {}
        self.channel, self.pattern, self.party_type, self.mcc = {}, {}, {}, {}; self.n_mcc = 0
        self.hours, self.weekdays = [0] * 24, [0] * 7
        self.party = {}                                        # name -> [times seen, last seen, mean log amount]
        self.day_count, self.day_spend = RobustBaseline(1.0), RobustBaseline(0.3)
        self.today, self.today_n, self.today_spend = None, 0, 0.0
        self.last10 = {"DEBIT": deque(maxlen=10), "CREDIT": deque(maxlen=10)}
        self.recent = deque(); self.last_ts = None; self.balance = {}; self.devices, self.places = {}, {}
        self.mean, self.m2 = {"DEBIT": 0.0, "CREDIT": 0.0}, {"DEBIT": 0.0, "CREDIT": 0.0}

    # ------------------------------------------------------------------ features (read only)
    def features(self, t, extra=()):
        """extra: hypothetical earlier events, used only by the stress tests."""
        x = math.log10(t.amount); side = self.amount[t.direction]; day, hour, wd = clock(t.ts); f = {}
        known = len(side.v) >= 5; z = side.z(x) if known else 0.0; ch = self.by_channel.get((t.channel, t.direction)); seen = self.party.get(t.party) if t.party else None
        recent = self.recent if not extra else list(self.recent) + list(extra); last = max([self.last_ts or t.ts] + [e[0] for e in extra])
        n5, n30, n24, n7, new24, fail24, spent = velocity(recent, t.ts)
        f["log_amount"] = x; f["amount_z"] = z
        f["amount_rank_tail"] = -math.log10(max(side.share_at_or_above(x), 1e-3)) if known else 0.0
        f["amount_z_in_channel"] = ch.z(x) if ch and len(ch.v) >= 20 else z
        l = self.last10[t.direction]; f["recent_amount_shift"] = (sum(l) / len(l) - side.median()) if len(l) >= 5 and known else 0.0
        f["amount_vs_party"] = x - seen[2] if seen else 0.0
        total = spent + (t.amount if t.direction == "DEBIT" else 0.0)
        f["spend_24h_z"] = self.day_spend.z(math.log10(1 + total)) if len(self.day_spend.v) >= 5 else 0.0
        b = self.balance.get(t.account); f["share_of_balance"] = math.nan if t.direction == "CREDIT" or b is None else (1.5 if b <= 0 else min(1.5, t.amount / b))
        f["hour_sin"], f["hour_cos"] = math.sin(hour * math.pi / 12), math.cos(hour * math.pi / 12)
        f["hour_rarity"] = hour_rarity(self.hours, hour); f["weekday_rarity"] = -math.log10((self.weekdays[wd] + 1) / (sum(self.weekdays) + 7) * 7); f["is_weekend"] = float(wd >= 5)
        f["log_gap_minutes"] = math.log10(1 + max(0.0, t.ts - last) / 60); f["log_n_5min"], f["log_n_30min"] = math.log1p(n5), math.log1p(n30)
        ready = len(self.day_count.v) >= 5; f["count_24h_z"] = self.day_count.z(n24 + 1) if ready else 0.0
        f["week_activity"] = math.log10((n7 + 1) / (7 * max(self.day_count.median(), 0.5) + 1)) if ready else 0.0; f["failed_24h"] = math.log1p(fail24)
        f["channel_rarity"] = rarity(self.channel, t.channel, self.n); f["pattern_rarity"] = rarity(self.pattern, (t.channel, t.direction, t.party_type), self.n); f["is_credit"] = float(t.direction == "CREDIT")
        new = float(bool(t.party) and seen is None); f["party_new"] = new
        f["party_familiarity"] = math.log1p(min(seen[0], 50)) if seen else 0.0
        f["party_days_since"] = math.log10(1 + min(365.0, (t.ts - seen[1]) / DAY)) if seen else (2.6 if new else 0.0)
        f["party_missing"] = float(not t.party); f["party_type_rarity"] = rarity(self.party_type, (t.party_type, t.direction), self.n); f["new_parties_24h"] = math.log1p(new24)
        f["merchant_category_rarity"] = rarity(self.mcc, t.mcc, self.n_mcc) if t.mcc and self.n_mcc >= 30 else 0.0
        big = min(max(z, 0.0), 6.0); f["large_x_new_party"] = big * new; f["large_x_rare_pattern"] = big * f["pattern_rarity"] / 3
        f["large_x_rare_hour"] = big * max(f["hour_rarity"], 0.0); f["burst_x_new_party"] = f["log_n_30min"] * (new + f["new_parties_24h"])
        return f

    # ------------------------------------------------------------------ updates
    def commit(self, t, learn=True):
        day, hour, wd = clock(t.ts); new = int(bool(t.party) and t.party not in self.party)
        self.recent.append((t.ts, t.amount if t.direction == "DEBIT" else -t.amount, new, int(t.failed)))
        while self.recent and t.ts - self.recent[0][0] > 7 * DAY: self.recent.popleft()
        if t.balance_after is not None and t.balance_after == t.balance_after: self.balance[t.account] = t.balance_after
        self.last_ts = max(self.last_ts or t.ts, t.ts)
        if learn: self.learn(t)

    def learn(self, t):
        """Adds an accepted transaction to the baseline."""
        x = math.log10(t.amount); day, hour, wd = clock(t.ts); s = t.direction
        if self.today is None: self.today = day
        if day > self.today:
            self.day_count.add(self.today_n); self.day_spend.add(math.log10(1 + self.today_spend))
            for _ in range(min(day - self.today - 1, 30)): self.day_count.add(0); self.day_spend.add(0.0)
            self.today, self.today_n, self.today_spend = day, 0, 0.0
        self.today_n += 1; self.today_spend += t.amount if s == "DEBIT" and not t.failed else 0.0
        self.n += 1; self.amount[s].add(x); self.last10[s].append(x); self.by_channel.setdefault((t.channel, s), RobustBaseline()).add(x)
        k = len(self.amount[s].v); d = t.amount - self.mean[s]; self.mean[s] += d / k; self.m2[s] += d * (t.amount - self.mean[s])
        for c, key in ((self.channel, t.channel), (self.pattern, (t.channel, s, t.party_type)), (self.party_type, (t.party_type, s))): c[key] = c.get(key, 0) + 1
        if t.mcc: self.mcc[t.mcc] = self.mcc.get(t.mcc, 0) + 1; self.n_mcc += 1
        self.hours[int(hour)] += 1; self.weekdays[wd] += 1
        if t.party:
            p = self.party.setdefault(t.party, [0, t.ts, 0.0]); p[0] += 1; p[1] = max(p[1], t.ts); p[2] += (x - p[2]) / p[0]

    def profile(self):
        """Readable summary of what has been learned."""
        a = self.amount["DEBIT"]; k = len(a.v)
        return {"transactions_learned": self.n, "debit_mean": round(self.mean["DEBIT"], 2), "debit_std": round((self.m2["DEBIT"] / k) ** 0.5, 2) if k else None,
                **({f"debit_p{p}": round(10 ** a.q(p / 100), 2) for p in (25, 50, 75, 95, 99)} if k else {}), "known_parties": len(self.party),
                "channel_share": {c: round(v / self.n, 3) for c, v in sorted(self.channel.items(), key=lambda i: -i[1])[:6]} if self.n else {},
                "typical_transactions_per_day": self.day_count.median() if self.day_count.v else None}
