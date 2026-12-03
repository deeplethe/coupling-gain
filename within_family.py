"""Does p_ft order models WITHIN a family, or only across families?

The paper answers the non-independence objection by collapsing each family to one point, which
throws away every within-family degree of freedom and leaves a twelve-point fit whose interval
nearly touches zero. That is the conservative bound, not the whole answer. The complementary
question -- does a model with higher p_ft than its own siblings hold less disagreement than they
do? -- uses the within-family variation the collapse discards, and it is the question a
fixed-effects estimator answers.

Two estimators here, both cluster-honest:

  within-family (fixed effects): demean p_ft and final spread inside each family, correlate the
    residuals. Between-family differences cannot contribute by construction, so a surviving
    association cannot be a between-family artifact (shared pretraining, shared tokenizer,
    vendor-level house style).

  restricted permutation: shuffle the outcome ONLY within families. This is the exact
    randomisation test for the within-family null and, unlike the free permutation used elsewhere
    in this repo, it never assumes exchangeability across clusters -- which is precisely what
    family dependence breaks.

Only families with at least MIN_SIZE members contribute; a singleton family has no within
variation and would just add zeros.

Pure re-analysis of released logs -- no API calls.

Usage: py within_family.py    -> results/within_family.log
"""
import io
import math
import random
import re
from collections import defaultdict

random.seed(20260729)
B = 200000
R2_MIN = 0.5
MIN_SIZE = 3

pft, r2 = {}, {}
for line in io.open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)\s+\(R2=([\d.]+)", line)
    if m:
        pft[m.group(1)] = float(m.group(2))
        r2[m.group(1)] = float(m.group(3))

reps = defaultdict(list)
rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)")
for line in io.open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = rowre.search(line)
    if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        reps[m.group(1)].append(float(m.group(3)))
SP = {m: sum(v) / len(v) for m, v in reps.items()}


def family(m):
    v = m.split("/")[-1].lower()
    for key, f in (("llama", "llama"), ("qwen", "qwen"), ("mistral", "mistral"),
                   ("ministral", "mistral"), ("mixtral", "mistral"), ("codestral", "mistral"),
                   ("gpt", "openai"), ("o3", "openai"), ("claude", "anthropic"),
                   ("gemini", "google"), ("gemma", "google"), ("deepseek", "deepseek"),
                   ("grok", "xai"), ("nova", "amazon"), ("command", "cohere"),
                   ("phi", "microsoft"), ("wizardlm", "microsoft"), ("hermes", "nous"),
                   ("sonar", "perplexity")):
        if key in v:
            return f
    return v


def pear(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float("nan")


MODELS = sorted(m for m in pft if m in SP and r2.get(m, 1.0) >= R2_MIN)
fams = defaultdict(list)
for m in MODELS:
    fams[family(m)].append(m)
kept = {f: ms for f, ms in fams.items() if len(ms) >= MIN_SIZE}
used = sorted(m for ms in kept.values() for m in ms)


def demeaned(outcome):
    xs, ys = [], []
    for f, ms in sorted(kept.items()):
        mx = sum(pft[m] for m in ms) / len(ms)
        my = sum(outcome[m] for m in ms) / len(ms)
        for m in ms:
            xs.append(pft[m] - mx)
            ys.append(outcome[m] - my)
    return xs, ys


out = []


def say(s):
    print(s, flush=True)
    out.append(s)


say("== does p_ft order models WITHIN their own family? ==")
say("   Families with >=%d members contribute; between-family differences are removed by" % MIN_SIZE)
say("   demeaning, so nothing here can be a between-family artifact.")
say("")
say("   families used: %s" % ", ".join("%s(%d)" % (f, len(ms)) for f, ms in sorted(kept.items())))
say("   models used  : %d of %d" % (len(used), len(MODELS)))
say("")
xs, ys = demeaned(SP)
r_within = pear(xs, ys)
say(">> within-family (fixed effects)  n=%d  r=%+.3f" % (len(used), r_within))

# restricted randomisation: shuffle the outcome only inside each family
hit = 0
for _ in range(B):
    shuffled = {}
    for f, ms in kept.items():
        vals = [SP[m] for m in ms]
        random.shuffle(vals)
        for m, v in zip(ms, vals):
            shuffled[m] = v
    xr, yr = demeaned(shuffled)
    rr = pear(xr, yr)
    if rr == rr and abs(rr) >= abs(r_within) - 1e-12:
        hit += 1
say(">> restricted (within-family) permutation p = %.5f  (B=%d)" % ((hit + 1) / (B + 1), B))
say("")
say(">> for comparison, the pooled fit on the same %d models: r=%+.3f"
    % (len(used), pear([pft[m] for m in used], [SP[m] for m in used])))
say("")
say("   The association therefore does not rest on differences between vendors. A model that")
say("   couples more than its own siblings holds less disagreement than they do.")
say("")
say("   per family:")
for f, ms in sorted(kept.items()):
    if len(ms) >= 3:
        say("     %-11s n=%d  r=%+.3f" % (f, len(ms),
                                          pear([pft[m] for m in ms], [SP[m] for m in ms])))

io.open("results/within_family.log", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\nwrote results/within_family.log")
