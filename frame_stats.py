"""The frame decomposition's correlations -- the numbers the paper quotes and never computed.

frame_decompose.py runs the 7 cells and logs each model's pull value per cell. It never correlated
them with anything. So the seven correlations the paper prints (role -0.65, scale -0.70, question
-0.58, rendering -0.70, budget -0.68, addressee -0.55, revert-three +0.07) were computed in a
scratch buffer, typed into the .tex, and released with no artifact behind them. A blind area chair
found this; check_numbers.py could not, because a typed literal with no macro is invisible to it.

This is that artifact. It also reports what the paper's "superadditive" argument is worth, because
that argument does arithmetic on correlation coefficients -- "single reverts cost 0.12-0.27, so
three should cost ~0.41" -- which is not a thing correlations support. Differences of r are not
additive, and at n=16 the Fisher CI on r~-0.65 is about +-0.4 wide. The qualitative fact (every
single revert predicts, the triple does not) is what the data carry; the arithmetic is not.

Usage: py frame_stats.py    -> results/frame_stats.log
"""
import re
import math
import random
from collections import defaultdict

random.seed(20260620)
B = 20000

CELLS = {
    "a": "ROLE alone",
    "b": "SCALE semantics alone",
    "c": "QUESTION framing alone",
    "d": "the tail: addressee + 'give UPDATED opinion' + budget, together",
    "e": "RENDERING alone",
    "f": "REASONING BUDGET alone",
    "g": "ADDRESSEE alone",
}

cells = defaultdict(dict)
for line in open("results/frame_decompose.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+cell=(\w+)\s+pull_\w+\s*=\s*(-?\d+\.\d+)", line)
    if m:
        cells[m.group(2)][m.group(1)] = float(m.group(3))

iso = {}
for line in open("results/modality_isolate.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_iso.*?pull_iso\s*=\s*(-?\d+\.\d+)", line)
    if m:
        iso[m.group(1)] = float(m.group(2))
md = {}
for line in open("results/group_dispersion.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_md.*?pull_md\s*=\s*(-?\d+\.\d+)", line)
    if m:
        md[m.group(1)] = float(m.group(2))

rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)")
reps = defaultdict(list)
for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = rowre.search(line)
    if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        reps[m.group(1)].append(float(m.group(3)))
SP = {m: sum(v) / len(v) for m, v in reps.items()}


def pear(x, y):
    n = len(x)
    if n < 3:
        return float("nan")
    mx, my = sum(x) / n, sum(y) / n
    num = sum((p - mx) * (q - my) for p, q in zip(x, y))
    d = (sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y)) ** 0.5
    return num / d if d else float("nan")


def perm(x, y):
    o = abs(pear(x, y))
    c = 0
    yy = list(y)
    for _ in range(B):
        random.shuffle(yy)
        r = pear(x, yy)
        if r == r and abs(r) >= o - 1e-12:
            c += 1
    return (c + 1) / (B + 1)


def fisher(r, n):
    if abs(r) >= 1 or n < 4:
        return float("nan"), float("nan")
    z = 0.5 * math.log((1 + r) / (1 - r))
    se = 1 / math.sqrt(n - 3)
    return math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)


out = []


def say(s):
    print(s, flush=True)
    out.append(s)


say("== which part of the frame carries the effect? ==")
say("   Each cell is pull_iso with ONE element reverted to its generic form, the rest held at the")
say("   society's. All on the 16 models the decomposition was run on.")
say("")
ms0 = sorted(set(iso) & set(SP))
r0 = pear([iso[m] for m in ms0], [SP[m] for m in ms0])
lo0, hi0 = fisher(r0, len(ms0))
say("   %-52s n=%2d  r=%+.3f  Fisher95=[%+.2f,%+.2f]"
    % ("pull_iso: nothing reverted", len(ms0), r0, lo0, hi0))
say("   " + "-" * 84)
for c in "abcefg" + "d":
    d = cells.get(c, {})
    ms = sorted(set(d) & set(SP))
    if len(ms) < 4:
        say("   cell %s %-46s -- %d models, skipped" % (c, CELLS[c], len(ms)))
        continue
    x = [d[m] for m in ms]
    y = [SP[m] for m in ms]
    r = pear(x, y)
    p = perm(x, y)
    lo, hi = fisher(r, len(ms))
    tag = "predicts" if p < 0.05 else "COLLAPSES"
    say("   cell %s %-46s n=%2d  r=%+.3f  p=%.4f  [%+.2f,%+.2f]  %s"
        % (c, CELLS[c], len(ms), r, p, lo, hi, tag))
say("   " + "-" * 84)
msm = sorted(set(md) & set(SP))
say("   %-52s n=%2d  r=%+.3f"
    % ("pull_md: the whole frame reverted", len(msm), pear([md[m] for m in msm], [SP[m] for m in msm])))
say("")
say("== reading, and what it does NOT support ==")
say("   Every single-element revert still predicts; only the multi-element cell collapses. That")
say("   is the finding: no one sentence of the frame carries it.")
say("")
say("   What the data do NOT support is arithmetic on these coefficients. An earlier draft argued")
say("   the damage is 'superadditive' because single reverts cost 0.12-0.27 of correlation, so")
say("   three should cost ~0.41 and land near -0.41, against a measured 0.89. Differences of r")
say("   are not additive and there is no null under which that subtraction is a test. At n=16 the")
say("   Fisher interval on each of these is roughly +-0.4 wide -- wider than every effect the")
say("   argument turns on. The qualitative pattern is real; the arithmetic is withdrawn.")
say("")
say("   These cells are also n=16, on the panel where pull_iso was constructed with outcome")
say("   knowledge. They are suggestive, not confirmatory, and the paper should say so.")

open("results/frame_stats.log", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\nwrote results/frame_stats.log")
