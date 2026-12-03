"""gamma <-> p_ft anti-correlation (Prop.4 driver) over ALL models with BOTH measured, + a
leave-one-model-out robustness check (the reviewer's must-do). gamma: gamma_reps.log (closed,
n=20) + open_gamma.log + open_gamma2.log (open). p_ft: transfer_group_ft.log. qwen-2.5-7b has
p_ft but its gamma probe failed (small model, no parseable STANCE) -> excluded."""
import re
import random

random.seed(20260620)

gam = {}
for fn in ["results/gamma_reps.log", "results/open_gamma.log", "results/open_gamma2.log",
           "results/open_gamma3.log"]:
    try:
        for line in open(fn, encoding="utf-8", errors="replace"):
            m = re.search(r">>\s+(\S+)\s+gamma\s*=\s*(-?\d+\.\d+)", line)
            if m:
                gam[m.group(1)] = float(m.group(2))
    except FileNotFoundError:
        pass

pft = {}
for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)", line)
    if m:
        pft[m.group(1)] = float(m.group(2))

rows = [(k, gam[k], pft[k]) for k in gam if k in pft]


def pear(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    n = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    d = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return n / d if d else 0.0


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


def spear(rs):
    g = [r[1] for r in rs]
    p = [r[2] for r in rs]
    return pear(rankavg(g), rankavg(p))


def permp(rs, B=50000):
    rho = spear(rs)
    g = [r[1] for r in rs]
    p = [r[2] for r in rs]
    rg = rankavg(g)
    c = sum(1 for _ in range(B) if abs(pear(rg, rankavg(random.sample(p, len(p))))) >= abs(rho))
    return rho, c / B


rho, p = permp(rows)
print("n = %d models (gamma & p_ft)" % len(rows))
for k, g, pf in sorted(rows, key=lambda t: t[1]):
    print("  %-42s gamma=%.3f  p_ft=%+.3f" % (k, g, pf))
print("\nFULL: Spearman rho(gamma,p_ft) = %.3f   permutation p = %.4f   (n=%d)" % (rho, p, len(rows)))
pr = pear([r[1] for r in rows], [r[2] for r in rows])
print("      Pearson r = %.3f" % pr)
print("--- leave-one-model-out ---")
worst = None
for i in range(len(rows)):
    sub = rows[:i] + rows[i + 1:]
    r2, p2 = permp(sub, B=20000)
    flag = "" if (r2 < 0 and p2 < 0.05) else "  <-- not sig"
    print("  drop %-26s rho=%.3f  p=%.4f%s" % (rows[i][0], r2, p2, flag))
    if worst is None or p2 > worst:
        worst = p2
print("\nworst leave-one-out p = %.4f" % worst)
