"""Every solver test, shared out over several processes: python tests/run_all.py [part of a test name ...]
Each test runs once, in one of the processes. The longest tests of the last run (tests/.durations.json) are handed out first."""
import json, os, re, subprocess, sys, tempfile, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); STORE = os.path.join(ROOT, "tests", ".durations.json"); N = max(1, (os.cpu_count() or 4) - 2)
ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")


def pytest(args, out=None): return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args], cwd=ROOT, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace").stdout


def main():
    t0 = time.time(); ids = [l.strip() for l in pytest(["--collect-only", "tests"]).splitlines() if "::" in l and not l.startswith("ERROR")]
    if sys.argv[1:]: ids = [i for i in ids if any(a in i for a in sys.argv[1:])]
    try: known = json.load(open(STORE))
    except (OSError, ValueError): known = {}
    ids.sort(key=lambda i: -known.get(i, 5.0)); total = sum(known.get(i, 5.0) for i in ids); jobs = []; now = []
    for i in ids:                                                           # small packets, so that no process waits long for another
        now.append(i)
        if sum(known.get(k, 5.0) for k in now) > min(total / N / 6, 40): jobs.append(now); now = []
    if now: jobs.append(now)
    lock = threading.Lock(); done = {}; bad = []; count = dict(passed=0, failed=0, skipped=0, error=0); base = tempfile.mkdtemp(prefix="motion_tests_")
    def work():
        while True:
            with lock:
                if not jobs: return
                job = jobs.pop(0); k = len(jobs)
            out = pytest(["--durations=0", "-vv", f"--basetemp={os.path.join(base, str(k))}", *job])
            with lock:
                for s, i in re.findall(r"^([\d.]+)s call +(.+?)\s*$", out, re.M): done[i] = float(s)
                n = 0; last = out.strip().splitlines()[-1] if out.strip() else ""
                for c, w in re.findall(r"(\d+) (passed|failed|skipped|error)", last): count[w] += int(c); n += int(c)
                if "failed" in last or "error" in last or n != len(job): bad.append(out)
    T = [threading.Thread(target=work) for _ in range(N)]; [t.start() for t in T]; [t.join() for t in T]
    json.dump({**known, **done}, open(STORE, "w"), indent=0)
    for o in bad: print(o)
    ran = sum(count.values()); print(f"{count} of {len(ids)} tests in {time.time() - t0:.0f} s"); print("longest:", ", ".join(f"{i.split('::')[-1]} {s:.0f} s" for i, s in sorted(done.items(), key=lambda x: -x[1])[:6]))
    sys.exit(1 if bad or ran != len(ids) else 0)


if __name__ == "__main__": main()
