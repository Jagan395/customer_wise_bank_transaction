"""Finds a customer and loads that customer's selected model and behavioural memory (cached)."""
import json, pickle
from collections import OrderedDict
from ..training import model_registry as reg
from ..utils import config as C


class CustomerModelLoader:
    def __init__(self, algorithm=None, cache=200, live_dir=None):
        self.algorithm = algorithm or reg.selected_algorithm()
        if not self.algorithm: raise RuntimeError("no algorithm selected yet: run `python main.py compare`")
        self.live = live_dir or C.ARTIFACTS / "live_states"; self.cache, self.size = OrderedDict(), cache; f = C.ARTIFACTS / "customer_index.json"; self.index = json.loads(f.read_text()) if f.exists() else {}

    def resolve(self, customer_id): return customer_id if (C.STATES / f"{customer_id}.pkl").exists() and customer_id.startswith("customer_") else self.index.get(customer_id)

    def get(self, customer):
        """(model, preprocessor, thresholds, state). Live state wins over the state left by the historical replay."""
        if customer not in self.cache:
            live = self.live / f"{customer}.pkl"; bundle = reg.load(self.algorithm, customer)
            with open(live if live.exists() else C.STATES / f"{customer}.pkl", "rb") as f: state = pickle.load(f)          # only files written by this project
            self.cache[customer] = (*bundle, state)
            if len(self.cache) > self.size: self.cache.popitem(last=False)
        self.cache.move_to_end(customer); return self.cache[customer]

    def save_state(self, customer):
        self.live.mkdir(parents=True, exist_ok=True); p = self.live / f"{customer}.pkl"; t = p.with_suffix(".tmp")
        with open(t, "wb") as f: pickle.dump(self.cache[customer][3], f)
        t.replace(p)                                     # atomic: a crash never leaves half a file
