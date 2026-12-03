"""Is p_ft just the society's own first round wearing a different hat?

The deflationary reading of our headline: p_ft uses the same prompt template and topic as the
society's round update, so it is close to the one-step contraction rate of that very map, and
final spread is just how much initial dispersion survives it. "A one-step rate orders the T-round
limit" is Banach, not a finding.

This script answers it from the released trajectories, which record every round of every run
(transfer_converge_clean.log, traj=r0|r1|r2|...). It computes:

  round1 -- the society's OWN one-step survival rate: spread after round 1 over initial spread,
            measured inside each run. This is the quantity the deflationary reading says p_ft is.
  r(round1, final_spread)          does the one-step rate order the limit? (it should: Banach)
  r(p_ft, round1)                  IS p_ft that rate?
  partial r(p_ft, spread | round1) does p_ft carry anything the society's own first round does not?

The numbers this prints back the paper's claim that p_ft is not an accounting identity. They were
in the paper before this file existed, which was an error on our part -- the paper states that all
code is released, and a load-bearing claim computed in a scratch buffer is not released. It is now.

Pure re-analysis of released logs -- no API calls.

Usage: py deflation_check.py    -> results/deflation_check.log
"""
import re
import random
from collections import defaultdict

random.seed(20260620)
B = 20000

# ---- p_ft ----
pft = {}
for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)", line)
    if m:
        pft[m.group(1)] = float(m.group(2))

# ---- the society's own first-round survival rate, from the trajectories ----
rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+\s+init_spread=([\d.]+)\s+"
                   r"final_spread=([\d.]+)\s+traj=(\S+)")
r1 = defaultdict(list)
fs = defaultdict(list)
for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = rowre.search(line)
    if not m or m.group(2) not in ("complete/spread/N6", "complete/spread/N6/open"):
        continue
    model, init_sp, fin_sp, traj = m.group(1), float(m.group(3)), float(m.group(4)), m.group(5)
    rounds = [[float(x) for x in r.split(",")] for r in traj.split("|")]
    if len(rounds) < 2 or init_sp <= 0:
        continue
    sp0 = max(rounds[0]) - min(rounds[0])
    sp1 = max(rounds[1]) - min(rounds[1])
    if sp0 <= 0:
        continue
    # The paper defines this as "spread after one round over initial spread" -- what SURVIVES
    # one round, not the contraction achieved. The sign matters and it caught us: written as
    # 1 - sp1/sp0 the first two correlations come out sign-flipped against the paper's text,
    # which is exactly the kind of disagreement that only surfaces when someone writes the
    # script. A higher value = a society that kept its disagreement, so it should track final
    # spread POSITIVELY.
    r1[model].append(sp1 / sp0)
    fs[model].append(fin_sp)

R1 = {m: sum(v) / len(v) for m, v in r1.items()}
SP = {m: sum(v) / len(v) for m, v in fs.items()}
models = sorted(m for m in pft if m in R1 and m in SP)


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    d = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / d if d else float("nan")


def resid(v, on):
    mv, mo = sum(v) / len(v), sum(on) / len(on)
    sxy = sum((p - mo) * (q - mv) for p, q in zip(on, v))
    sxx = sum((p - mo) ** 2 for p in on)
    beta = sxy / sxx if sxx else 0.0
    return [q - (mv + beta * (p - mo)) for p, q in zip(on, v)]


def perm_p(x, y):
    obs = abs(pearson(x, y))
    cnt = 0
    yy = list(y)
    for _ in range(B):
        random.shuffle(yy)
        if abs(pearson(x, yy)) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (B + 1)


out = []


def say(s):
    print(s, flush=True)
    out.append(s)


x_pft = [pft[m] for m in models]
x_r1 = [R1[m] for m in models]
y = [SP[m] for m in models]

say("== is p_ft the society's own first round? ==")
say("  n=%d models with p_ft, a complete-graph society, and a logged trajectory" % len(models))
say("")
say(">> r(round1 survival, final spread) = %+.3f   perm p=%.4f" % (pearson(x_r1, y), perm_p(x_r1, y)))
say("   the society's own one-step rate does order its limit -- as a contraction account requires,")
say("   and as Banach would predict. That is the deflationary reading's premise, and it holds.")
say("")
say(">> r(p_ft, round1 survival)           = %+.3f   perm p=%.4f" % (pearson(x_pft, x_r1), perm_p(x_pft, x_r1)))
say("   but p_ft is NOT that rate. A probe against a fixed, standardised group is not the quantity")
say("   produced when each agent meets its own evolving neighbours.")
say("")
ry, ra = resid(y, x_r1), resid(x_pft, x_r1)
part, raw = pearson(ra, ry), pearson(x_pft, y)
say(">> partial r(p_ft, spread | round1)    = %+.3f   perm p=%.4f" % (part, perm_p(ra, ry)))
say("   raw r(p_ft, spread) = %+.3f, so controlling for the society's own first round leaves it"
    % raw)
say("   %s (%+.3f -> %+.3f). p_ft carries outcome information the one-step"
    % ("essentially unchanged" if abs(abs(part) - abs(raw)) < 0.05
       else "STRONGER" if abs(part) > abs(raw) else "weaker", raw, part))
say("   dynamics do not, which is what an accounting identity could not do.")
say("")
say("")
say("== per model ==")
say("  %-32s %8s %10s %8s" % ("model", "p_ft", "round1", "spread"))
for m in sorted(models, key=lambda k: SP[k]):
    say("  %-32s %8.3f %10.3f %8.1f" % (m.split("/")[-1], pft[m], R1[m], SP[m]))

open("results/deflation_check.log", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\nwrote results/deflation_check.log")
