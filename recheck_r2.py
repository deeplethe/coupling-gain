"""R2-filter robustness re-check of the gamma<->p_ft anti-correlation.
Recompute each model's gamma using ONLY reps with R2>=THR (uniformly across closed+open),
join with p_ft, and recompute Spearman rho + permutation p. Compare to the unfiltered result.
"""
import re
import random
from collections import defaultdict

random.seed(20260620)
THR = 0.5

GLOGS = ["results/gamma_reps.log", "results/open_gamma.log",
         "results/open_gamma2.log", "results/open_gamma3.log"]
reps = defaultdict(list)
for fn in GLOGS:
    try:
        for line in open(fn, encoding="utf-8", errors="replace"):
            m = re.search(r"(\S+)\s+rep\d+:\s*gamma=([\-0-9.]+)\s*\(R2=([\-0-9.a-z]+)\)", line)
            if m:
                try:
                    r2 = float(m.group(3))
                except ValueError:
                    r2 = float("nan")
                reps[m.group(1)].append((float(m.group(2)), r2))
    except FileNotFoundError:
        pass

pft = {}
for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)", line)
    if m:
        pft[m.group(1)] = float(m.group(2))


def gamma_filtered(vals):
    keep = [g for g, r in vals if r == r and r >= THR]
    return (sum(keep) / len(keep)) if keep else None, len(keep), len(vals)


def gamma_raw(vals):
    gs = [g for g, r in vals if g == g]
    return (sum(gs) / len(gs)) if gs else None


def pear(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = (sum((x - ma) ** 2 for x in a)) ** 0.5
    db = (sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / (da * db) if da and db else 0.0


def rankavg(v):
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


def spearman_perm(g, p, B=50000):
    rho = pear(rankavg(g), rankavg(p))
    rg = rankavg(g)
    c = sum(1 for _ in range(B) if abs(pear(rg, rankavg(random.sample(p, len(p))))) >= abs(rho))
    return rho, c / B


def report(tag, getg):
    rows = []
    dropped = 0
    for mdl in reps:
        if mdl not in pft:
            continue
        g = getg(reps[mdl])
        gv = g[0] if isinstance(g, tuple) else g
        if gv is None:
            dropped += 1
            continue
        rows.append((mdl, gv, pft[mdl]))
    g = [r[1] for r in rows]
    p = [r[2] for r in rows]
    rho, pp = spearman_perm(g, p)
    pr = pear(g, p)
    print("%-22s n=%2d  Spearman rho=%.3f  perm p=%.4f  Pearson r=%.3f  (models w/o gamma dropped=%d)"
          % (tag, len(rows), rho, pp, pr, dropped))
    return rows


print("=== gamma<->p_ft, RAW (no R2 filter) vs R2>=%.1f filter ===" % THR)
report("RAW gamma", gamma_raw)
rows_f = report("R2>=0.5 filtered", lambda v: gamma_filtered(v))
# how many reps each model retains under the filter (flag heavy losers)
print("\nmodels losing >=50%% of reps under R2>=%.1f:" % THR)
for mdl in sorted(reps):
    if mdl in pft:
        _, kept, tot = gamma_filtered(reps[mdl])
        if tot and kept / tot < 0.5:
            print("  %-42s kept %d/%d" % (mdl, kept, tot))
