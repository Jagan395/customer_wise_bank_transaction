"""Step 0: inspects every customer, writes the data-quality report and builds the leakage-safe features."""
import json
import pandas as pd
from .loader import list_customers
from ..features.build_dataset import build
from ..utils import config as C, parallel
from ..utils.logging import get_logger


def main(customers=None, workers=None):
    log = get_logger("inspect"); cs = customers or list_customers(); log.info(f"{len(cs)} customer files"); ok, bad = parallel.run(build, cs, log, workers); C.REPORTS.mkdir(parents=True, exist_ok=True)
    q = pd.DataFrame(list(ok.values()) + [{"customer_file": c, "error": e} for c, e in bad.items()]).set_index("customer_file").sort_index()
    if not customers:
        q.to_csv(C.REPORTS / "data_quality_by_customer.csv"); (C.ARTIFACTS / "customer_index.json").write_text(json.dumps({v: k for k, v in q.customer_id.dropna().items()}))
    log.info(f"built {len(ok)}, failed {len(bad)}; eligible: " + ", ".join(f"{a} {int(q['eligible_' + a].sum())}" for a in C.ALGORITHMS)); return q
