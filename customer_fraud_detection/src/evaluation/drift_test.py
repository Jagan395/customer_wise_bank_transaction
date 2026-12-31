"""Does a controlled baseline resist being taught bad behaviour? Two synthetic attacks: slowly growing, and the same large payment every night."""
import numpy as np, pandas as pd
from ..data.loader import list_customers
from ..training.baseline_updates import slow_takeover
from ..utils import config as C, parallel


def main(n=100):
    cs = np.random.default_rng(C.SEED + 2).choice(list_customers(), n, replace=False).tolist(); D = []
    for name, g in (("slowly_growing", True), ("same_large_payment", False)): ok, bad = parallel.run(slow_takeover, cs, growth=g); D.append(pd.DataFrame(ok.values()).assign(attack=name)); assert not bad, bad
    d = pd.concat(D); d.to_csv(C.REPORTS / "controlled_baseline_test.csv", index=False); print(d.groupby("attack")[["always_learn", "controlled", "controlled_first_flag_day"]].mean().round(3).to_string()); return d


if __name__ == "__main__": main()
