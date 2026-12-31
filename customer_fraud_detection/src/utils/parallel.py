"""Runs one function per customer in several processes. A failing customer is reported, never hidden."""
import os, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from . import config as C


def _init():
    from threadpoolctl import threadpool_limits
    global _limit; _limit = threadpool_limits(1)


def _safe(fn, c, kw):
    try: return c, fn(c, **kw), None
    except Exception as e: return c, None, f"{type(e).__name__}: {e} @ {traceback.format_exc().strip().splitlines()[-3].strip()}"


def run(fn, customers, log=None, workers=None, **kw):
    out, bad, t0 = {}, {}, time.time()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
    with ProcessPoolExecutor(min(workers or C.WORKERS, max(1, len(customers))), initializer=_init) as ex:
        for i, f in enumerate(as_completed([ex.submit(_safe, fn, c, kw) for c in customers]), 1):
            c, r, e = f.result(); (bad if e else out)[c] = e or r
            if log and (e or i % 100 == 0 or i == len(customers)): log.info(f"{i}/{len(customers)} done, {len(bad)} failed, {time.time()-t0:.0f}s" + (f" | {c}: {e}" if e else ""))
    return dict(sorted(out.items())), dict(sorted(bad.items()))
