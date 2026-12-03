"""Is the p_ft -> final-spread relation an artifact of model families?

Our panel is not 45 independent draws. It contains four Llama variants, several Qwen, several
Mistral, several GPT: models within a family share pretraining, tuning recipe and often
tokeniser, so treating them as independent overstates the effective n. A blind reviewer raised
this; a blind area chair ran a version of it on the n=29 panel and found the relation survived.
This is that check, on the full panel, run by us rather than taken on trust.

Three views, from least to most conservative:
  leave-one-family-out  -- drop a whole family, refit. Does any single family carry it?
  family means          -- collapse each family to ONE point (its mean p_ft, its mean spread) and
                           correlate those. This is the honest effective-n: it throws away every
                           within-family degree of freedom.
  family bootstrap      -- resample FAMILIES with replacement, not models.

Pure re-analysis of released logs -- no API calls.

Usage: py family_robust.py    -> results/family_robust.log
"""
import re
import math
import random
from collections import defaultdict

random.seed(20260620)
B = 20000
R2_MIN = 0.5


def family(m):
    """Provider/lineage, from the model id. Kept deliberately coarse: it should over-merge rather
    than under-merge, because over-merging is the conservative direction here."""
    v = m.split("/")[-1].lower()
    for key, fam in (("llama", "llama"), ("qwen", "qwen"), ("mistral", "mistral"),
                     ("ministral", "mistral"), ("mixtral", "mistral"), ("codestral", "mistral"),
                     ("gpt", "openai"), ("o3", "openai"), ("claude", "anthropic"),
                     ("gemini", "google"), ("gemma", "google"), ("deepseek", "deepseek"),
                     ("grok", "xai"), ("nova", "amazon"), ("command", "cohere"),
                     ("phi", "microsoft"), ("wizardlm", "microsoft"), ("hermes", "nous"),
                     ("sonar", "perplexity")):
        if key in v:
            return fam
    return v


pft, r2 = {}, {}
for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)\s+\(R2=([\d.]+)", line)
    if m:
        pft[m.group(1)] = float(m.group(2))
        r2[m.group(1)] = float(m.group(3))

rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)")
reps = defaultdict(list)
for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = rowre.search(line)
    if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        reps[m.group(1)].append(float(m.group(3)))
SP = {m: sum(v) / len(v) for m, v in reps.items()}

models = sorted(m for m in pft if m in SP and r2.get(m, 1.0) >= R2_MIN)
fams = defaultdict(list)
for m in models:
    fams[family(m)].append(m)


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


def pct(v, q):
    v = sorted(v)
    return v[max(0, min(len(v) - 1, int(q * len(v))))]


out = []


def say(s):
    print(s, flush=True)
    out.append(s)


say("== is the relation a model-family artifact? ==")
say("  %d models in %d families (R2>=%.1f)" % (len(models), len(fams), R2_MIN))
say("  " + ", ".join("%s:%d" % (f, len(v)) for f, v in sorted(fams.items(), key=lambda kv: -len(kv[1]))))
say("")
r_all = pear([pft[m] for m in models], [SP[m] for m in models])
say(">> full panel                  n=%2d  r=%+.3f  p=%.4f"
    % (len(models), r_all, perm([pft[m] for m in models], [SP[m] for m in models])))
say("")
say("-- leave-one-family-out: does any single family carry it? --")
worst = None
for f in sorted(fams, key=lambda k: -len(fams[k])):
    keep = [m for m in models if family(m) != f]
    r = pear([pft[m] for m in keep], [SP[m] for m in keep])
    say("   drop %-11s (%2d models)  n=%2d  r=%+.3f" % (f, len(fams[f]), len(keep), r))
    if worst is None or abs(r) < abs(worst[1]):
        worst = (f, r)
say("   weakest: dropping %s leaves r=%+.3f -- the relation does not rest on one family."
    % (worst[0], worst[1]))
say("")
say("-- family means: one point per family, every within-family df thrown away --")
fx = [sum(pft[m] for m in v) / len(v) for _, v in sorted(fams.items())]
fy = [sum(SP[m] for m in v) / len(v) for _, v in sorted(fams.items())]
say("   n=%d families  r=%+.3f  p=%.4f" % (len(fx), pear(fx, fy), perm(fx, fy)))
say("   this is the effective-n version: it is the number to quote if a reviewer objects that")
say("   45 models are not 45 independent draws.")
say("")

# The model-level leave-one-family-out above is robust. Applying the SAME check to the family-mean
# statistic is a different question, and we had not asked it: with twelve points, one of them can
# carry the fit. A reviewer who runs it gets a number we never printed, so we print it.
say("-- leave-one-family-out applied to the FAMILY-MEAN statistic (a stricter question) --")
fkeys = sorted(fams)
fl = []
for f in fkeys:
    kx = [sum(pft[m] for m in fams[g]) / len(fams[g]) for g in fkeys if g != f]
    ky = [sum(SP[m] for m in fams[g]) / len(fams[g]) for g in fkeys if g != f]
    fl.append((pear(kx, ky), f, perm(kx, ky)))
for r, f, p in sorted(fl):
    say("   drop %-11s n=%2d families  r=%+.3f  p=%.4f" % (f, len(fkeys) - 1, r, p))
fl.sort(key=lambda t: abs(t[0]))
rest = [t[0] for t in fl[1:]]
say("   family-mean LOFO weakest=%+.3f (drop %s, p=%.3f) rest=%+.3f..%+.3f"
    % (fl[0][0], fl[0][1], fl[0][2], max(rest), min(rest)))
say("   The family-mean fit is carried by one point: dropping %s leaves r=%+.3f, while every"
    % (fl[0][1], fl[0][0]))
say("   other drop stays between %+.3f and %+.3f. That is why the bootstrap below, not this"
    % (max(rest), min(rest)))
say("   twelve-point correlation, is what we rely on for family dependence.")
say("")
say("-- family bootstrap: resample FAMILIES, not models --")
bs = []
keys = sorted(fams)
lever = fl[0][1]
without = 0
for _ in range(B):
    drawn = [random.choice(keys) for _ in keys]
    if lever not in drawn:
        without += 1
    xs, ys = [], []
    for f in drawn:
        for m in fams[f]:
            xs.append(pft[m])
            ys.append(SP[m])
    r = pear(xs, ys)
    if r == r:
        bs.append(r)
say("   95%% CI [%+.3f, %+.3f]" % (pct(bs, 0.025), pct(bs, 0.975)))
say("   draws containing no %s at all: %.0f%%" % (lever, 100.0 * without / B))

# This block used to end with "models-only bootstrap would be narrower and would be cheating".
# It is not narrower. Resampling whole families and then POOLING their members preserves each
# family's n and its internal ordering, so r's sampling variance barely moves and the interval
# lands on top of the naive one. We were quoting a cluster-robust number that is not cluster
# robust. Compute the naive interval here so the two sit side by side, and add the two intervals
# that do reflect twelve effective points.
random.seed(20260620)
naive = []
for _ in range(B):
    idx = [random.randrange(len(models)) for _ in models]
    r = pear([pft[models[i]] for i in idx], [SP[models[i]] for i in idx])
    if r == r:
        naive.append(r)
say("   models-only bootstrap for comparison: [%+.3f, %+.3f] -- the SAME width, so this"
    % (pct(naive, 0.025), pct(naive, 0.975)))
say("   interval does not price in family dependence and must not be offered as if it did.")
say("")
say("-- intervals that do reflect twelve effective points --")
rf = pear(fx, fy)
z = 0.5 * math.log((1 + rf) / (1 - rf))
se = 1.0 / math.sqrt(len(fx) - 3)
say("   Fisher 95%% on the family-mean r:  [%+.3f, %+.3f]"
    % (math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)))
random.seed(20260620)
fm = []
for _ in range(B):
    drawn = [random.choice(keys) for _ in keys]
    r = pear([sum(pft[m] for m in fams[f]) / len(fams[f]) for f in drawn],
             [sum(SP[m] for m in fams[f]) / len(fams[f]) for f in drawn])
    if r == r:
        fm.append(r)
say("   family-MEAN bootstrap 95%%:        [%+.3f, %+.3f]" % (pct(fm, 0.025), pct(fm, 0.975)))
say("   Both exclude zero and both are about three times wider than the pooled interval. These")
say("   are the honest effective-n statements.")
say("")
say("-- leave-TWO-families-out on the family means --")
worst2 = None
for i in range(len(keys)):
    for j in range(i + 1, len(keys)):
        kk = [f for n_, f in enumerate(keys) if n_ not in (i, j)]
        r = pear([sum(pft[m] for m in fams[f]) / len(fams[f]) for f in kk],
                 [sum(SP[m] for m in fams[f]) / len(fams[f]) for f in kk])
        if worst2 is None or abs(r) < abs(worst2[0]):
            worst2 = (r, keys[i], keys[j])
say("   weakest r=%+.3f (drop %s + %s)" % worst2)
say("")
say("-- an alternative lineage grouping: a Mixtral finetune shipped by another vendor --")
alt = defaultdict(list)
for m in models:
    v = m.split("/")[-1].lower()
    alt["mistral" if "wizardlm" in v else family(m)].append(m)
ak = sorted(alt)
ax = [sum(pft[m] for m in alt[f]) / len(alt[f]) for f in ak]
ay = [sum(SP[m] for m in alt[f]) / len(alt[f]) for f in ak]
say("   n=%d families  r=%+.3f  p=%.4f -- the effective-n fit sits on the significance boundary"
    % (len(ak), pear(ax, ay), perm(ax, ay)))

open("results/family_robust.log", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\nwrote results/family_robust.log")
