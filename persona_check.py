"""Does the registered p_ft still order societies whose agents are not clones?

p_ft was elicited from a bare model against a fixed neighbour group. The headline societies are
six copies of that model differing only in an initial number. This asks whether the same,
already-registered coefficient orders societies in which each agent carries a distinct resident
persona -- the first modification anyone building such a system makes, and the PIMMUR principle
the protocol otherwise waives.

Nothing is refit. p_ft comes from results/transfer_group_ft.log exactly as the headline analysis
reads it, and the persona societies are scored against it. The clone societies at the same initial
spread are reported alongside so the two are like-for-like.

Pure re-analysis of released logs -- no API calls.

Usage: py persona_check.py    -> results/persona_check.log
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

pft, r2 = {}, {}
for line in io.open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)\s+\(R2=([\d.]+)", line)
    if m:
        pft[m.group(1)] = float(m.group(2))
        r2[m.group(1)] = float(m.group(3))

clone = defaultdict(list)
rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)")
for line in io.open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = rowre.search(line)
    if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        clone[m.group(1)].append(float(m.group(3)))

pers = defaultdict(list)
for path in sorted(glob.glob("results/persona_society*.log")):
    cur = None
    for line in io.open(path, encoding="utf-8", errors="replace"):
        h = re.search(r"== persona society == (\S+) ", line)
        if h:
            cur = h.group(1)
            continue
        m = re.search(r"^\s+(\S+)\s+rep\d+ final_spread=([\d.]+)", line)
        if m and cur and m.group(1) == cur:
            pers[cur].append(float(m.group(2)))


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


ms = sorted(m for m in pers if m in pft and r2.get(m, 1.0) >= R2_MIN and len(pers[m]) >= 3)
x = [pft[m] for m in ms]
yp = [sum(pers[m]) / len(pers[m]) for m in ms]
both = [m for m in ms if m in clone]

say("== does the registered p_ft order societies of NON-CLONE agents? ==")
say("   Six residents with distinct occupations and daily circumstances, personas rotated against")
say("   initial stance across reps so the two are not confounded. Everything else -- topic, N=6,")
say("   T=4, complete graph, initial stances -- is identical to the headline societies, and p_ft")
say("   is the already-registered value, not refit.")
say("")
say(">> persona societies   n=%d  r=%+.3f  perm p=%.4f" % (len(ms), pear(x, yp), perm(x, yp)))
if len(both) >= 4:
    yc = [sum(clone[m]) / len(clone[m]) for m in both]
    say(">> clone societies     n=%d  r=%+.3f   (same models, headline condition)"
        % (len(both), pear([pft[m] for m in both], yc)))
    say(">> the two outcome vectors correlate r=%+.3f"
        % pear([sum(pers[m]) / len(pers[m]) for m in both], yc))
    say("")
    mp = sum(sum(pers[m]) / len(pers[m]) for m in both) / len(both)
    mc = sum(yc) / len(both)
    say("   mean final spread: personas %.1f vs clones %.1f (%+.1f)" % (mp, mc, mp - mc))
say("")
say("   model                                      p_ft   persona  clone")
for m in sorted(ms, key=lambda k: -pft[k]):
    c = ("%6.1f" % (sum(clone[m]) / len(clone[m]))) if m in clone else "     -"
    say("   %-42s %+6.3f %8.1f %s" % (m, pft[m], sum(pers[m]) / len(pers[m]), c))

io.open("results/persona_check.log", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\nwrote results/persona_check.log")
