"""Which program state wrote a file: the git commit, read from the program's own folder."""
from __future__ import annotations

import functools
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, timeout=10, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()


@functools.lru_cache(maxsize=1)
def program():
    """commit, its date (ISO, local offset) and whether files were changed since. Without git: the commit alone from the .git folder, or 'unknown'."""
    d = dict(program="motion-analysis", commit="unknown", commit_date="", modified=None)
    try:
        if os.path.normcase(os.path.realpath(_git("rev-parse", "--show-toplevel"))) != os.path.normcase(os.path.realpath(ROOT)): return d      # someone else's repository
        d["commit"] = _git("rev-parse", "HEAD"); d["commit_date"] = _git("show", "-s", "--date=format-local:%Y-%m-%dT%H:%M:%S%z", "--format=%cd"); d["modified"] = bool(_git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError):
        try:
            g = os.path.join(ROOT, ".git"); h = open(os.path.join(g, "HEAD")).read().strip()
            if h.startswith("ref: "):
                p = os.path.join(g, *h[5:].split("/"))
                h = open(p).read().strip() if os.path.exists(p) else next(l.split()[0] for l in open(os.path.join(g, "packed-refs")) if l.strip().endswith(h[5:]))
            d["commit"] = h
        except (OSError, StopIteration): pass
    return d
