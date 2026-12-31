import logging, sys
from .config import LOGS


def get_logger(name):
    log = logging.getLogger(name)
    if not log.handlers:
        LOGS.mkdir(parents=True, exist_ok=True); fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        for h in (logging.FileHandler(LOGS / f"{name}.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
            h.setFormatter(fmt); log.addHandler(h)
        log.setLevel(logging.INFO); log.propagate = False
    return log
