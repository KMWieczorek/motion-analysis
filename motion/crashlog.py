"""Log file next to the program folder. Python errors and native crashes both leave a trace there."""
from __future__ import annotations

import faulthandler
import sys
import time
import traceback
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "motion.log"
_fh = None


def log(text, path=None):
    try:
        with open(path or LOG, "a", encoding="utf-8") as fh: fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")
    except OSError: pass


def enable(path=None):
    """Native crashes: faulthandler writes the stack of every thread. Uncaught Python errors: full traceback."""
    global _fh
    log("program started", path)
    try: _fh = open(path or LOG, "a", encoding="utf-8"); faulthandler.enable(_fh, all_threads=True)
    except OSError: return
    old = sys.excepthook
    def hook(kind, value, tb):
        log("uncaught error\n" + "".join(traceback.format_exception(kind, value, tb)), path)
        if sys.stderr is not None: old(kind, value, tb)
    sys.excepthook = hook
