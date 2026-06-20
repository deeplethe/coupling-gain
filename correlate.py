"""Quantitative p_ft <-> final-spread correlation across ALL models (closed + open) that have
both -- a powered replacement for the 5-model 5/5 binary. High p_ft (yielder) should give LOW
final spread (converge); low p_ft (resister) HIGH spread (hold) => strong NEGATIVE correlation.
Permutation test for the p-value (no scipy needed)."""
import re
import random

random.seed(20260620)

pf = {}
for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)", line)
    if m:
        pf[m.group(1)] = float(m.group(2))

rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)")
tmp = {}
for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = rowre.search(line)
    if not m:
        continue
    model, cond, val = m.group(1), m.group(2), float(m.group(3))
    if cond in ("complete/spread/N6", "complete/spread/N6/open"):
        tmp.setdefault(model, []).append(val)
fs = {k: sum(v) / len(v) for k, v in tmp.items()}

rows = [(mdl, pf[mdl], fs[mdl]) for mdl in pf if mdl in fs]
xs = [a for _, a, _ in rows]
ys = [b for _, _, b in rows]
n = len(xs)


def pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = (sum((x - ma) ** 2 for x in a)) ** 0.5
    db = (sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / (da * db) if da and db else float("nan")


def rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0] * len(v)
    for i, idx in enumerate(order):
        r[idx] = i
    return r


r = pearson(xs, ys)
rho = pearson(rank(xs), rank(ys))
B = 20000
cnt = sum(1 for _ in range(B)
          if abs(pearson(rank(xs), rank(random.sample(ys, len(ys))))) >= abs(rho))
p = cnt / B

print("n = %d models with both p_ft and final_spread" % n)
for mdl, a, b in sorted(rows, key=lambda t: -t[1]):
    tag = "yielder" if a >= 0.15 else "resister"
    print("  %-42s p_ft=%+.3f  spread=%5.1f  %s" % (mdl, a, b, tag))
print("\nPearson r = %.3f   Spearman rho = %.3f   permutation p = %.4f  (n=%d)" % (r, rho, p, n))
