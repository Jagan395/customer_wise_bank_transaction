"""Reads one customer's file at a time, so customers can never be mixed."""
import pandas as pd
from ..utils.config import CUSTOMER_DIR

REQUIRED = ["transaction_id", "customer_file", "customer_id", "account_id", "timestamp", "amount", "direction", "channel"]
OPTIONAL = ["status", "counterparty", "counterparty_type", "mcc", "balance_after", "ip_address", "device_id", "city", "state", "country"]


def list_customers():
    return sorted(p.stem for p in CUSTOMER_DIR.glob("customer_*.csv"))


def load_raw(customer):
    """The file exactly as stored; text columns stay text."""
    return pd.read_csv(CUSTOMER_DIR / f"{customer}.csv", dtype={c: str for c in REQUIRED + OPTIONAL if c not in ("amount", "balance_after")})
