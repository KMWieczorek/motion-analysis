"""Start menu launcher (run by pythonw.exe, no console). It belongs to the run copy of the program: <project>/run is a clone of main, apart from the
folder that is worked in, and uses <project>/.venv. Every start: 1. bring the copy to origin/main if that is possible, 2. check the packages,
3. start the program. An update never blocks the start and never discards changes. Failures are shown in a box and written to launcher.log."""
import ctypes, os, subprocess, sys, traceback

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); LOG = os.path.join(APP, "launcher.log")
try: sys.stdout = sys.stderr = open(LOG, "w", encoding="utf-8", errors="replace", buffering=1)      # pythonw has none of its own
except OSError: pass


def box(text):
    print(text)
    if not os.environ.get("MOTION_LAUNCHER_TEST"): ctypes.windll.user32.MessageBoxW(None, text, "Motion Analysis", 0x10)


def git(*args, timeout=15):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")                          # no sign-in windows at the start
    return subprocess.run(["git", "-C", APP, *args], capture_output=True, text=True, timeout=timeout, creationflags=subprocess.CREATE_NO_WINDOW, encoding="utf-8", errors="replace", env=env)


def update():
    try:
        if os.path.basename(APP) != "run": print("update: this is not the run copy, skipped"); return    # never touch the folder that is worked in
        f = git("fetch", "--quiet", "origin", "main", timeout=10)
        if f.returncode: print("update: fetch failed (offline?), starting the installed version:", f.stderr.strip()[:300]); return
        dirty = git("status", "--porcelain", "--untracked-files=no").stdout.strip()
        if dirty: print("update: this copy has local changes, not updated:\n" + dirty); return
        old, new = (git("rev-parse", x).stdout.strip() for x in ("HEAD", "origin/main"))
        if old == new: print("update: already on", new[:9]); return
        c = git("checkout", "--quiet", "--detach", "origin/main", timeout=60); print(f"update: {old[:9]} to {new[:9]}" if not c.returncode else "update: checkout failed: " + c.stderr.strip()[:300])
    except Exception as e: print(f"update: skipped ({type(e).__name__}: {e})")


def main():
    print("launcher start,", sys.executable); update(); os.chdir(APP); sys.path.insert(0, APP)
    try: ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Motion.Analysis.App")          # own button and icon in the taskbar
    except Exception: pass
    try: from motion import gui
    except ImportError as e: box(f"A package is missing or damaged: {e}\n\nIn a terminal run:\n\"{os.path.join(os.path.dirname(sys.executable), 'python.exe')}\" -m pip install -r \"{os.path.join(APP, 'requirements.txt')}\""); return
    gui.main()


if __name__ == "__main__":
    try: main()
    except SystemExit as e:
        if e.code not in (0, None): box(f"The program ended with code {e.code}.\nDetails: {LOG}")
    except BaseException: box("Motion Analysis could not start.\n\n" + traceback.format_exc()[-1500:] + f"\n\nDetails: {LOG}")
