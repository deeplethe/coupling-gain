"""Run the heterogeneous-persona society on the whole gated panel, one process per model.

Same driver shape as run_panel_spread40.py: resumable (a model with K complete reps is skipped),
per-model logs so one bad model cannot poison the rest, bounded concurrency.

Usage: py run_persona_panel.py [--jobs 6] [--dry]
"""
import glob
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from persona_society import gated_panel, K  # noqa: E402

JOBS = 6


def reps_done():
    have = {}
    for f in glob.glob("results/persona_society*.log"):
        cur = None
        for line in open(f, encoding="utf-8", errors="replace"):
            h = re.search(r"== persona society == (\S+) ", line)
            if h:
                cur = h.group(1)
                continue
            if cur and re.search(r"rep\d+ final_spread=", line):
                have[cur] = have.get(cur, 0) + 1
    return have


def main():
    jobs = JOBS
    if "--jobs" in sys.argv:
        jobs = int(sys.argv[sys.argv.index("--jobs") + 1])
    panel = gated_panel()
    have = reps_done()
    todo = [m for m in panel if have.get(m, 0) < K]
    print("gated panel %d | already complete: %d | to run: %d"
          % (len(panel), len(panel) - len(todo), len(todo)))
    print("estimated calls: %d" % (len(todo) * K * 6 * 4))
    if "--dry" in sys.argv:
        return

    running, queued, t0, done = {}, list(todo), time.time(), []
    while queued or running:
        while queued and len(running) < jobs:
            m = queued.pop(0)
            p = subprocess.Popen([sys.executable, "persona_society.py", "--sep", m],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            running[m] = p
            print("[%5.1fm] start  %s  (%d running, %d queued)"
                  % ((time.time() - t0) / 60, m, len(running), len(queued)), flush=True)
        for m, p in list(running.items()):
            if p.poll() is not None:
                del running[m]
                done.append(m)
                print("[%5.1fm] done   %s  rc=%s  (%d/%d)"
                      % ((time.time() - t0) / 60, m, p.returncode, len(done), len(todo)),
                      flush=True)
        time.sleep(4)
    print("[%5.1fm] ALL DONE: %d models" % ((time.time() - t0) / 60, len(done)))


if __name__ == "__main__":
    main()
