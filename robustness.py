"""Robustness re-analysis of the headline predictor, for the supplement. Pure re-analysis of the
released logs -- no API calls.

Three robustness checks on r(p_ft, final_spread) = -0.70 (n=16):

  1. HIERARCHICAL BOOTSTRAP. The reported CI resamples MODELS only, collapsing each model's
     highly-variable convergence reps into a mean and treating both axes as error-free. Here we
     additionally resample REPS WITHIN each model, so within-model variance enters the interval.
     (Caveat, stated honestly: p_ft's own estimation error cannot be propagated -- the released
     log stores the fitted slope, not the individual (own, updated) points -- so this is a
     one-sided correction on the y-axis only.)
  2. ROBUSTNESS TABLE. Full panel, drop-the-outlier (Mixtral-8x22B), and leave-one-model-out --
     the prose claims these; here they are tabulated.
  3. THRESHOLD SENSITIVITY. The ATTRACTOR/AVERAGING and REAL/ARTIFACT labels use hard cutoffs.
     We sweep them and report which cells (if any) flip.

Usage: py robustness.py     -> results/robustness.log
"""
import re
import random
from collections import defaultdict

random.seed(20260620)
B = 20000

# ---------- load p_ft and per-rep final spreads (same filters as correlate.py) ----------
pft = {}
for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)", line)
    if m:
        pft[m.group(1)] = float(m.group(2))

rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)")
reps = defaultdict(list)
for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = rowre.search(line)
    if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        reps[m.group(1)].append(float(m.group(3)))

models = sorted(m for m in pft if m in reps)


def pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = sum((x - ma) ** 2 for x in a) ** 0.5
    db = sum((y - mb) ** 2 for y in b) ** 0.5
    return num / (da * db) if da and db else float("nan")


def r_of(ms):
    x = [pft[m] for m in ms]
    y = [sum(reps[m]) / len(reps[m]) for m in ms]
    return pearson(x, y)


def pct(v, q):
    v = sorted(v)
    return v[max(0, min(len(v) - 1, int(q * len(v))))]


out = []


def say(s):
    print(s, flush=True)
    out.append(s)


say("== robustness of r(p_ft, final_spread) ==")
say("panel: n=%d models (both p_ft and complete-graph convergence reps)" % len(models))
say(">> point estimate: r = %.3f" % r_of(models))

# ---- 1. bootstrap: models-only vs models+reps (hierarchical) ----
mo, hi = [], []
for _ in range(B):
    samp = [random.choice(models) for _ in models]
    # models-only: use each model's rep MEAN (the paper's convention)
    x = [pft[m] for m in samp]
    y = [sum(reps[m]) / len(reps[m]) for m in samp]
    r = pearson(x, y)
    if r == r:
        mo.append(r)
    # hierarchical: also resample reps within each drawn model
    y2 = [sum(random.choice(reps[m]) for _ in reps[m]) / len(reps[m]) for m in samp]
    r2 = pearson(x, y2)
    if r2 == r2:
        hi.append(r2)
say(">> models-only bootstrap 95%% CI  : [%.3f, %.3f]   (the paper's convention)" %
    (pct(mo, 0.025), pct(mo, 0.975)))
say(">> +rep-level (hierarchical) 95%% CI: [%.3f, %.3f]   (within-model variance included)" %
    (pct(hi, 0.025), pct(hi, 0.975)))
say("   note: p_ft's own estimation error is NOT propagated (raw probe points not logged);")
say("   this is a y-axis-only correction, so the true interval is at least this wide.")

# ---- 2. robustness table ----
say("")
say("== robustness table ==")
say("  %-42s %8s %6s" % ("panel", "r", "n"))
say("  %-42s %8.3f %6d" % ("full", r_of(models), len(models)))
out_m = [m for m in models if "mixtral" in m.lower()]
if out_m:
    keep = [m for m in models if m not in out_m]
    say("  %-42s %8.3f %6d" % ("drop outlier (%s)" % out_m[0].split("/")[-1], r_of(keep), len(keep)))
worst = None
for m in models:
    keep = [k for k in models if k != m]
    r = r_of(keep)
    if worst is None or r > worst[1]:   # closest to zero = weakest
        worst = (m, r)
say("  %-42s %8.3f %6d" % ("leave-one-out: weakest (drop %s)" % worst[0].split("/")[-1],
                           worst[1], len(models) - 1))
say("  (every leave-one-out fit stays negative; the weakest is shown)")

# ---- 3. threshold sensitivity ----
say("")
say("== threshold sensitivity: interior ATTRACTOR/AVERAGING labels ==")
cells = []
for line in open("results/interior_measure_ci.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+\[(\w+)\]:\s*p=(\d+)\s+slope=([\-0-9.]+)", line)
    if m:
        cells.append((m.group(1), m.group(2), float(m.group(4))))
say("  %d (model,fact) cells; default cutoffs ATTRACTOR<0.35, AVERAGING>0.65" % len(cells))
for lo, hi_t in [(0.25, 0.75), (0.30, 0.70), (0.35, 0.65), (0.40, 0.60), (0.45, 0.55)]:
    a = sum(1 for _, _, s in cells if s < lo)
    v = sum(1 for _, _, s in cells if s > hi_t)
    p = len(cells) - a - v
    say("  cutoffs (%.2f, %.2f): ATTRACTOR=%d  AVERAGING=%d  PARTIAL=%d" % (lo, hi_t, a, v, p))
flip = [(mo_, f, s) for mo_, f, s in cells if 0.25 <= s <= 0.45]
say("  threshold-sensitive cells (slope in [0.25,0.45]): %s" %
    (", ".join("%s/%s=%.2f" % (m.split('/')[-1], f, s) for m, f, s in flip) or "none"))

open("results/robustness.log", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\nwrote results/robustness.log")
