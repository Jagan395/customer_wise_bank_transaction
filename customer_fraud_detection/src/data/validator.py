"""Checks one customer file and reports problems. Rows are never dropped silently: every removal is counted."""
import pandas as pd
from .loader import REQUIRED, OPTIONAL

BANK_ENTRIES = {"CHARGES", "INTEREST"}        # created by the bank, not by the customer


def validate(d):
    """Returns (clean rows in time order, report)."""
    r = {"rows": len(d), "columns": len(d.columns), "missing_required_columns": ",".join(c for c in REQUIRED if c not in d)}
    if r["missing_required_columns"]:
        return d.iloc[:0], r
    r["optional_columns_absent"] = ",".join(c for c in OPTIONAL if c not in d)
    d = d.copy()
    for c in OPTIONAL:
        if c not in d: d[c] = None
    d["timestamp"] = pd.to_datetime(d.timestamp, errors="coerce"); d["amount"] = pd.to_numeric(d.amount, errors="coerce")
    d["balance_after"] = pd.to_numeric(d.balance_after, errors="coerce")
    bad_time, bad_amount, bad_side = d.timestamp.isna(), ~(d.amount > 0), ~d.direction.isin(["DEBIT", "CREDIT"])
    dup = d.transaction_id.duplicated()
    r.update(customers_in_file=d.customer_id.nunique(), invalid_timestamps=int(bad_time.sum()), invalid_amounts=int(bad_amount.sum()),
             invalid_direction=int(bad_side.sum()), repeated_transaction_ids=int(dup.sum()),
             identical_rows_except_id=int(d.duplicated(["timestamp", "amount", "direction", "channel", "counterparty", "account_id"]).sum()),
             out_of_time_order=int((d.timestamp.diff().dt.total_seconds() < 0).sum()))
    for c in ("counterparty", "mcc", "balance_after", "ip_address"): r[f"missing_{c}_pct"] = round(100 * d[c].isna().mean(), 2)
    keep = ~(bad_time | bad_amount | bad_side | dup)
    d = d[keep].sort_values("timestamp", kind="stable")
    d["status"] = d.status.fillna("SUCCESS")
    d["scorable"] = ~(d.channel.isin(BANK_ENTRIES) | (d.status == "REVERSAL"))      # charges, interest and reversals are bank actions
    r.update(rows_removed_as_invalid=int((~keep).sum()), bank_generated_rows_not_scored=int((~d.scorable).sum()), usable_rows=int(d.scorable.sum()),
             failed_attempts=int((d.status == "FAILED").sum()), first=str(d.timestamp.min()), last=str(d.timestamp.max()),
             history_days=int((d.timestamp.max() - d.timestamp.min()).days) + 1 if len(d) else 0,
             constant_columns=",".join(c for c in d.columns if c not in ("customer_file", "customer_id", "scorable") and d[c].nunique(dropna=False) == 1),
             distinct_counterparties=d.counterparty.nunique(), channels=d.channel.nunique())
    return d.reset_index(drop=True), r
