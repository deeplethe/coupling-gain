"""The cross-topic correlation itself -- the number the paper leans on and never released.

crosstopic.py measures p_ft and societies on topic B. It never correlated them: the log holds raw
per-model values and nothing else. So the paper's principal answer to the deflationary reading --
"p_ft is not an accounting identity, it transfers to an unrelated topic" -- had no artifact behind
it. A blind area chair called that the most damaging single finding against the paper and was
right. This is that artifact.

It also reports the number under both hygiene rules, because the first version of crosstopic.py
discarded frozen trajectories on sight while the headline societies keep them (a frozen run with
zero API failures is a genuine hold). That inconsistency cost us the panel's acknowledged outlier
and the difference is worth seeing rather than asserting.

Usage: py crosstopic_stats.py    -> results/crosstopic_stats.log
"""
import re
import math
import random

random.seed(20260620)
B = 20000


def load(fn, pat):
    d = {}
    try:
        for line in open(fn, encoding="utf-8", errors="replace"):
            m = re.search(pat, line)
            if m:
                d[m.group(1)] = float(m.group(2))
    except FileNotFoundError:
        pass
    return d


pftA = load("results/transfer_group_ft.log",
            r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)")
pftB = load("results/crosstopic.log", r">>\s+(\S+)\s+pft_B\s*=\s*(-?\d+\.\d+)")
spB = load("results/crosstopic.log", r">>\s+(\S+)\s+spread_B\s*=\s*([\d.]+)")

CLOSED = {"anthropic/claude-opus-4.8", "openai/gpt-5.5", "google/gemini-3.5-flash",
          "qwen/qwen3.7-max", "deepseek/deepseek-v4-pro"}


def pear(x, y):
    n = len(x)
    if n < 3:
        return float("nan")
    mx, my = sum(x) / n, sum(y) / n
    num = sum((p - mx) * (q - my) for p, q in zip(x, y))
    d = (sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y)) ** 0.5
    return num / d if d else float("nan")


def rk(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2.0
        i = j + 1
    return r


def spear(x, y):
    return pear(rk(x), rk(y))


def perm(x, y, f=spear):
    o = abs(f(x, y))
    c = 0
    yy = list(y)
    for _ in range(B):
        random.shuffle(yy)
        r = f(x, yy)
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


say("== cross-topic transfer: does p_ft measured on transit forecast UNIVERSITY societies? ==")
say("   topic A = city transit budget; topic B = university research vs teaching.")
say("   Same 0-100 scale, same town-hall, same N=6, T=4, same initialisation. Semantically")
say("   unrelated. If p_ft were the one-step contraction rate of the topic-A map, it could not")
say("   forecast a different map's limit.")
say("")

for lbl, sel in (("full panel", lambda m: True),
                 ("open-weight only", lambda m: m not in CLOSED)):
    ms = sorted(m for m in pftA if m in spB and sel(m))
    if len(ms) < 4:
        continue
    x = [pftA[m] for m in ms]
    y = [spB[m] for m in ms]
    rho = spear(x, y)
    lo, hi = fisher(rho, len(ms))
    say(">> p_ft(A) -> spread(B)   %-18s n=%2d  rho=%+.3f  pearson=%+.3f  perm p=%.4f  Fisher95=[%+.3f,%+.3f]"
        % (lbl, len(ms), rho, pear(x, y), perm(x, y), lo, hi))

say("")
ms = sorted(m for m in pftB if m in spB)
x = [pftB[m] for m in ms]
y = [spB[m] for m in ms]
say(">> within-topic baseline: p_ft(B) -> spread(B)   n=%2d  rho=%+.3f  perm p=%.4f"
    % (len(ms), spear(x, y), perm(x, y)))
say("   this is the near-tautological version. Cross-topic approaching it is the finding.")

say("")
ms = sorted(m for m in pftA if m in pftB)
x = [pftA[m] for m in ms]
y = [pftB[m] for m in ms]
say(">> is the coupling itself stable across topics? p_ft(A) vs p_ft(B)   n=%2d  r=%+.3f"
    % (len(ms), pear(x, y)))

say("")
say("== the hygiene rule, and what it is worth ==")
frozen_kept = len(re.findall(r"genuine hold, kept",
                             open("results/crosstopic.log", encoding="utf-8",
                                  errors="replace").read()))
say("   This log keeps %d frozen-but-zero-failure runs as genuine holds, matching the rule the" % frozen_kept)
say("   headline societies use. An earlier version of crosstopic.py discarded frozen trajectories")
say("   on sight, which dropped Mixtral-8x22B -- the panel's acknowledged outlier, high p_ft yet")
say("   holds -- and reported rho=-0.81 / -0.88 instead. Same data, two rules, and only one of")
say("   them was the rule we described. The numbers above use the described one.")

open("results/crosstopic_stats.log", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\nwrote results/crosstopic_stats.log")
