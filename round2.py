"""Round 2 of the pre-registration, scored exactly as PREREGISTRATION.md fixed it.

The predictions and the R2>=0.5 exclusion rule are in commit 5c03c89, which contains the 18 new
models' p_ft values and predates the commit containing their societies. Nothing below is a choice
made after seeing an outcome.

Usage: py round2.py    -> results/round2.log
"""
import re
import math
import random
from collections import defaultdict

random.seed(20260620)
B = 20000

NEW = set("""anthropic/claude-sonnet-4.5 anthropic/claude-3-haiku openai/gpt-4o openai/gpt-4o-mini
openai/o3-mini openai/gpt-5 google/gemma-3-12b-it google/gemma-3-4b-it
meta-llama/llama-3.2-3b-instruct meta-llama/llama-3.2-11b-vision-instruct qwen/qwen3-30b-a3b
qwen/qwen3-14b deepseek/deepseek-r1-distill-llama-70b microsoft/wizardlm-2-8x22b
amazon/nova-pro-v1 amazon/nova-lite-v1 perplexity/sonar
nousresearch/hermes-3-llama-3.1-70b""".split())

# pre-registered: R2 >= 0.5. Named in advance: gemma-3-4b (0.21), claude-3-haiku (0.48).
R2_MIN = 0.5

pft, r2 = {}, {}
for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)\s+\(R2=([\d.]+)", line)
    if m:
        pft[m.group(1)] = float(m.group(2))
        r2[m.group(1)] = float(m.group(3))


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


iso = load("results/modality_isolate.log", r">>\s+(\S+)\s+resist_iso.*?pull_iso\s*=\s*(-?\d+\.\d+)")
md = load("results/group_dispersion.log", r">>\s+(\S+)\s+resist_md.*?pull_md\s*=\s*(-?\d+\.\d+)")

rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)")
reps = defaultdict(list)
for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = rowre.search(line)
    if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        reps[m.group(1)].append(float(m.group(3)))
SP = {m: sum(v) / len(v) for m, v in reps.items()}


def pear(x, y):
    n = len(x)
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


def perm1(x, y):
    """one-sided, as pre-registered: we predicted NEGATIVE"""
    o = pear(x, y)
    c = 0
    yy = list(y)
    for _ in range(B):
        random.shuffle(yy)
        if pear(x, yy) <= o + 1e-12:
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


def sel(pred, which, r2gate):
    ms = sorted(m for m in pred if m in SP
                and (which == "all" or (m in NEW) == (which == "new"))
                and (not r2gate or r2.get(m, 1.0) >= R2_MIN))
    return ms, [pred[m] for m in ms], [SP[m] for m in ms]


say("== ROUND 2, scored as pre-registered in commit 5c03c89 ==")
say("   (that commit holds these 18 p_ft values and predates their societies)")
say("")
say("-- PREDICTION 1+2: p_ft on the 18 NEW models alone, negative, p<0.05 one-sided --")
for gate, lbl in ((True, "R2>=0.5 (pre-registered)"), (False, "all 18 (both ways, as promised)")):
    ms, x, y = sel(pft, "new", gate)
    r = pear(x, y)
    lo, hi = fisher(r, len(ms))
    say("   %-32s n=%2d  r=%+.3f  rho=%+.3f  p1=%.4f  Fisher95=[%+.3f,%+.3f]"
        % (lbl, len(ms), r, spear(x, y), perm1(x, y), lo, hi))
say("")
say("-- PREDICTION 3: the pooled panel --")
for gate, lbl in ((True, "R2>=0.5 (pre-registered)"), (False, "all models")):
    ms, x, y = sel(pft, "all", gate)
    r = pear(x, y)
    lo, hi = fisher(r, len(ms))
    say("   %-32s n=%2d  r=%+.3f  rho=%+.3f  p1=%.4f  Fisher95=[%+.3f,%+.3f]"
        % (lbl, len(ms), r, spear(x, y), perm1(x, y), lo, hi))
say("")
say("-- PREDICTION 4: >=3 new convergers, panel past 10 --")
sp = sorted(SP.values())
gaps = sorted(((sp[i + 1] - sp[i], sp[i], sp[i + 1]) for i in range(len(sp) - 1)), reverse=True)
cut = (gaps[0][1] + gaps[0][2]) / 2.0
conv = [m for m in SP if SP[m] < cut]
say("   largest gap %.1f (%.1f -> %.1f); next %.1f; cut at %.1f"
    % (gaps[0][0], gaps[0][1], gaps[0][2], gaps[1][0], cut))
# An earlier version of this script gated predictions 1-3 on R2>=0.5 and scored THIS one ungated,
# which reports 3 new convergers and makes the prediction look met. Two of those three are the
# models the R2 rule excludes. The gate is pre-registered; it applies here too, and both scorings
# are printed so the difference cannot hide.
for gate, lbl in ((True, "R2>=0.5 (pre-registered -- THIS is the score)"), (False, "ungated")):
    C = [m for m in conv if (not gate or r2.get(m, 1.0) >= R2_MIN)]
    A = [m for m in SP if (not gate or r2.get(m, 1.0) >= R2_MIN)]
    nn = [m for m in C if m in NEW]
    say("   %-42s panel %d converge / %d hold (n=%d);  new convergers: %d %s"
        % (lbl, len(C), len(A) - len(C), len(A), len(nn),
           sorted(m.split("/")[-1] for m in nn)))
say("   VERDICT: predicted >=3 new convergers and a panel past 10. Under the pre-registered gate")
say("   the new models contribute 1 and the panel holds 8. PREDICTION 4 IS NOT MET.")
say("")
say("-- PREDICTION 5: the frame contrast on models neither probe had seen --")
say("   %-28s %5s %8s %8s %9s" % ("", "n", "r", "rho", "p1"))
for key, d in (("pull_iso (society frame)", iso), ("pull_md  (generic frame)", md)):
    ms, x, y = sel(d, "new", True)
    if len(ms) >= 4:
        say("   %-28s %5d %+8.3f %+8.3f %9.4f" % (key, len(ms), pear(x, y), spear(x, y), perm1(x, y)))


def williams(rjk, rjh, rkh, n):
    det = (1 - rjk ** 2 - rjh ** 2 - rkh ** 2) + 2 * rjk * rjh * rkh
    num = (rjk - rjh) * ((n - 1) * (1 + rkh)) ** 0.5
    den = (2 * ((n - 1) / (n - 3.0)) * det + ((rjk + rjh) ** 2 / 4.0) * (1 - rkh) ** 3) ** 0.5
    return (num / den if den > 0 else float("nan")), n - 3


# Two coefficients that differ are not a difference. Reporting one as significant and the other as
# not, and calling that a reproduction, is the Gelman/Stern error -- the one twobytwo.py's own
# docstring warns about. So the paired test runs HERE, on the prospective panel, whatever it says.
say("")
for gate, lbl in ((True, "R2>=0.5 (pre-registered)"), (False, "ungated")):
    ms = sorted(set(iso) & set(md) & set(SP) & NEW)
    ms = [m for m in ms if not gate or r2.get(m, 1.0) >= R2_MIN]
    if len(ms) < 5:
        continue
    a_ = [iso[m] for m in ms]
    b_ = [md[m] for m in ms]
    y = [SP[m] for m in ms]
    t, df = williams(pear(y, a_), pear(y, b_), pear(a_, b_), len(ms))
    say("   PAIRED TEST %-24s n=%2d  Williams t(%d)=%+.2f  ->  %s"
        % (lbl, len(ms), df, t, "significant" if abs(t) > 2.06 else "NOT significant"))
say("   The contrast is significant in sample (t(26)=-3.71) and pooled (t(43)=-3.45); on the")
say("   prospective models it is a direction, not a replication. The pre-registration predicted")
say("   the direction and explicitly declined to predict significance on 18 models -- but the")
say("   paper must not, and no longer does, describe this as the contrast reproducing.")
say("")
say("-- the whole panel, every probe --")
say("   %-28s %5s %8s %9s" % ("probe", "n", "r", "p1"))
for key, d in (("p_ft", pft), ("pull_iso", iso), ("pull_md", md)):
    ms, x, y = sel(d, "all", True)
    say("   %-28s %5d %+8.3f %9.4f" % (key, len(ms), pear(x, y), perm1(x, y)))

open("results/round2.log", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\nwrote results/round2.log")
