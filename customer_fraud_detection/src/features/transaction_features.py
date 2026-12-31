"""Amount, channel and beneficiary features."""
from bisect import bisect_left, insort


class RobustBaseline:
    """Sorted past values: median, spread and rank without assuming a bell curve. Outliers barely move it."""
    __slots__ = ("v", "floor")

    def __init__(self, floor=0.12): self.v, self.floor = [], floor
    def add(self, x): insort(self.v, x)
    def q(self, p): return self.v[min(len(self.v) - 1, int(p * len(self.v)))]
    def median(self): return self.q(0.5)
    def scale(self): return max(self.floor, (self.q(0.75) - self.q(0.25)) / 1.349)
    def z(self, x): return (x - self.median()) / self.scale()
    def share_at_or_above(self, x): return (len(self.v) - bisect_left(self.v, x) + 1) / (len(self.v) + 2)


def rarity(counts, key, total):
    """0 = always used, 3 = never seen (or below 0.1%). A frequency code, so no false order between categories."""
    from math import log10
    return -log10(max(counts.get(key, 0) / total, 1e-3)) if total else 0.0
