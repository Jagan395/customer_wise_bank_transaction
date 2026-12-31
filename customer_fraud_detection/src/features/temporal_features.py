"""Time and velocity features. Every function sees only events that happened before the transaction being scored."""
import math

DAY = 86400.0


def clock(ts):
    """ts: seconds, local Indian time."""
    d = int(ts // DAY); return d, (ts % DAY) / 3600.0, (d + 3) % 7       # day number, hour as a fraction, weekday (Monday = 0)


def hour_rarity(counts, hour):
    """How unusual this hour is for the customer: 0 = as common as an evenly spread day, positive = rarer."""
    n = sum(counts); h = int(hour)
    p = (0.25 * counts[h - 1] + 0.5 * counts[h] + 0.25 * counts[(h + 1) % 24] + 0.5) / (n + 12)
    return -math.log10(p * 24)


def velocity(recent, ts):
    """recent: past events (seconds, signed amount, is_new_party, failed) oldest first, at most 7 days."""
    n5 = n30 = n24 = n7 = new24 = fail24 = 0; spent = 0.0
    for t, a, new, failed in reversed(recent):
        age = ts - t
        if age > 7 * DAY: break
        n7 += 1
        if age <= DAY:
            n24 += 1; new24 += new; fail24 += failed
            if a > 0 and not failed: spent += a
            if age <= 1800:
                n30 += 1
                if age <= 300: n5 += 1
    return n5, n30, n24, n7, new24, fail24, spent
