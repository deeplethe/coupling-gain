"""Extend the spread-40 society sweep from 12 models to the whole gated panel.

Why this experiment. Every one of the 45 points behind the headline correlation sits at initial
spread 80, and six blind review rounds named that as the largest external-validity hole. A partial
answer already existed in results/panel_diagnostic.log -- twelve models run at initial spread 40,
where p_ft still orders final spread (r=-0.59, perm p=0.042) -- but twelve models is not the panel.
This runs the remaining models under exactly the same protocol so the claim can be made at n=45 on
both design points, and so the (slope, bias) diagnostic covers the predictor panel rather than a
quarter of it.

Protocol is panel_diagnostic.py's, unchanged: free-text town hall, N=6, T=4, complete graph,
init means 20/50/80, initial spread 40, K=3 reps. Each model gets its own log, so a failed model
does not poison the others and the run is resumable -- rerunning skips whatever is already
complete.

Usage: py run_panel_spread40.py [--jobs 6] [--dry]
"""
import os
import re
import subprocess
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
R2_MIN = 0.5
NEED = 9                      # 3 init means x 3 reps
JOBS = 6


def gated_panel():
    pft, r2 = {}, {}
    for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
        m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)\s+\(R2=([\d.]+)", line)
        if m:
            pft[m.group(1)] = float(m.group(2))
            r2[m.group(1)] = float(m.group(3))
    have_soc = set()
    rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)")
    for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
        m = rowre.search(line)
        if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
            have_soc.add(m.group(1))
    return sorted(m for m in pft if m in have_soc and r2.get(m, 1.0) >= R2_MIN)


def reps_done():
    import glob
    have = defaultdict(int)
    for f in glob.glob("results/panel_diagnostic*.log"):
        cur = None
        for line in open(f, encoding="utf-8", errors="replace"):
            h = re.search(r"== panel diagnostic == (\S+) ", line)
            if h:
                cur = h.group(1)
                continue
            if cur and re.search(r"^\s+\S+\s+init=\d+ rep\d+ init_mean=", line):
                have[cur] += 1
    return have


def main():
    jobs = JOBS
    dry = "--dry" in sys.argv
    if "--jobs" in sys.argv:
        jobs = int(sys.argv[sys.argv.index("--jobs") + 1])

    panel = gated_panel()
    have = reps_done()
    todo = [m for m in panel if have.get(m, 0) < NEED]
    print("gated panel %d | complete at spread 40: %d | to run: %d"
          % (len(panel), len(panel) - len(todo), len(todo)))
    print("estimated calls: %d" % (len(todo) * NEED * 6 * 4))
    if dry:
        for m in todo:
            print("  would run", m)
        return

    running, queued, t0 = {}, list(todo), time.time()
    finished = []
    while queued or running:
        while queued and len(running) < jobs:
            m = queued.pop(0)
            # each model writes results/panel_diagnostic__<slug>.log via --sep
            p = subprocess.Popen([sys.executable, "panel_diagnostic.py", "--sep", m],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            running[m] = p
            print("[%5.1fm] start  %s  (%d running, %d queued)"
                  % ((time.time() - t0) / 60, m, len(running), len(queued)), flush=True)
        for m, p in list(running.items()):
            if p.poll() is not None:
                del running[m]
                finished.append(m)
                print("[%5.1fm] done   %s  rc=%s  (%d/%d)"
                      % ((time.time() - t0) / 60, m, p.returncode, len(finished), len(todo)),
                      flush=True)
        time.sleep(4)
    print("[%5.1fm] ALL DONE: %d models" % ((time.time() - t0) / 60, len(finished)))


if __name__ == "__main__":
    main()
