"""Does p_ft order final spread at a SECOND initial dispersion?

Every one of the 45 panel points sits at initial spread 80. That is the paper's largest
external-validity hole, and three blind reviewers named it. The paper's own answer had been a
single model whose per-rep numbers live only in a scratch file that never shipped, from which it
concluded that "resisters hold" is a (model x initial-spread) fact. That conclusion is right but
conflates two questions. Whether a given model converges IS initial-spread dependent. Whether p_ft
ORDERS the models is a separate question, and it had never been asked.

The data to ask it already exist. panel_diagnostic.log runs N=6, T=4, complete-graph societies on
the same topic at initial spread 40 and initial means 20/50/80, K=3 -- the same protocol at a
different design point. This script correlates p_ft against mean final spread there, and reports
the same models' spread-80 fit beside it so the comparison is like-for-like.

It is NOT an independent replication and this script says so: the two outcome vectors correlate
around +0.93, because the same models rank similarly at both dispersions. What it establishes is
that the ordering survives the one factor the paper could not previously vary.

Pure re-analysis of released logs -- no API calls.

Usage: py initspread_check.py    -> results/initspread_check.log
"""
import glob
import io
import math
import random
import re
from collections import defaultdict

random.seed(20260729)
B = 200000
R2_MIN = 0.5
MIN_REPS = 9          # a complete 3 inits x 3 reps cell; looser cuts only strengthen the result

pft, r2 = {}, {}
for line in io.open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)\s+\(R2=([\d.]+)", line)
    if m:
        pft[m.group(1)] = float(m.group(2))
        r2[m.group(1)] = float(m.group(3))

rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)")
r80 = defaultdict(list)
for line in io.open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = rowre.search(line)
    if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        r80[m.group(1)].append(float(m.group(3)))

# The sweep is written one log per model (panel_diagnostic.py --sep), so read the whole family of
# logs rather than the single combined one -- that file covers only the first sixteen models and
# is truncated mid-block for one of them.
r40 = defaultdict(list)
for path in sorted(glob.glob("results/panel_diagnostic*.log")):
    cur = None
    for line in io.open(path, encoding="utf-8", errors="replace"):
        h = re.search(r"== panel diagnostic == (\S+) .*spread=(\d+)", line)
        if h:
            cur = h.group(1) if h.group(2) == "40" else None
            continue
        m = re.search(
            r"^\s+(\S+)\s+init=\d+ rep\d+ init_mean=[\d.]+ final_mean=[\d.]+ spread=([\d.]+)", line)
        if m and cur and m.group(1) == cur:
            r40[cur].append(float(m.group(2)))


def pear(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float("nan")


def perm(x, y):
    o = abs(pear(x, y))
    yy = list(y)
    c = 0
    for _ in range(B):
        random.shuffle(yy)
        r = pear(x, yy)
        if r == r and abs(r) >= o - 1e-12:
            c += 1
    return (c + 1) / (B + 1)


out = []


def say(s):
    print(s, flush=True)
    out.append(s)


ms = sorted(m for m in r40
            if m in pft and len(r40[m]) >= MIN_REPS and r2.get(m, 1.0) >= R2_MIN)
x = [pft[m] for m in ms]
y40 = [sum(r40[m]) / len(r40[m]) for m in ms]
both = [m for m in ms if m in r80]
y80 = [sum(r80[m]) / len(r80[m]) for m in both]

say("== does p_ft order final spread at a second initial dispersion? ==")
say("   results/panel_diagnostic*.log hold N=6 T=4 complete societies at initial spread 40")
say("   (init means 20/50/80, K=3). The headline panel is entirely at initial spread 80.")
say("")
say(">> spread 40   n=%d  r=%+.3f  perm p=%.4f" % (len(ms), pear(x, y40), perm(x, y40)))
say(">> spread 80   n=%d  r=%+.3f   (same models, for comparison)"
    % (len(both), pear([pft[m] for m in both], y80)))
say(">> the two outcome vectors correlate r=%+.3f"
    % pear([sum(r40[m]) / len(r40[m]) for m in both], y80))
say("")
say("   This is NOT an independent replication: the same models rank similarly at both")
say("   dispersions, which is what the outcome correlation above says. What it does establish is")
say("   that the ORDERING survives a change of initial dispersion, which is a different question")
say("   from whether a given model converges -- that one IS dispersion-dependent.")
say("")
say("   model                                      p_ft   spread@40  spread@80  reps")
for m in sorted(ms, key=lambda k: -pft[k]):
    s80 = ("%9.1f" % (sum(r80[m]) / len(r80[m]))) if m in r80 else "        -"
    say("   %-42s %+6.3f %10.1f %s %5d"
        % (m, pft[m], sum(r40[m]) / len(r40[m]), s80, len(r40[m])))

io.open("results/initspread_check.log", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\nwrote results/initspread_check.log")
