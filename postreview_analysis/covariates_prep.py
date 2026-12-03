"""Post-review analysis: threshold stability for Table 1 + per-model covariate table for joint models.
Read-only over released logs; run from the repository root."""
import csv
import glob
import itertools
import re
import sys
from collections import defaultdict

sys.path.insert(0, sys.argv[1])  # unused; kept so the argument order matches the recorded runs

# ---------- Table 1 threshold stability ----------
cells = []
for line in open("results/issues_ci.log", encoding="utf-8"):
    m = re.search(r">>\s+(\S+)\s+\[(\S+)\]:\s+slope=(-?[\d.]+).*?bias=([-+][\d.]+)", line)
    if m:
        cells.append((m.group(1).split("/")[-1], m.group(2), float(m.group(3)), float(m.group(4))))


def lab(s, b, sr, br, sa, ba):
    if s > sr and abs(b) < br:
        return "REAL"
    if s < sa or abs(b) > ba:
        return "ARTIFACT"
    return "MIXED"


base = {(m, i): lab(s, b, .7, 8, .4, 15) for m, i, s, b in cells}
print("cells=%d  baseline: %s" % (len(cells), dict((k, list(base.values()).count(k)) for k in ("REAL", "MIXED", "ARTIFACT"))))
grid = list(itertools.product([.5, .6, .7, .8, .9], [4, 6, 8, 10, 12], [.2, .3, .4, .5, .6], [10, 12, 15, 20, 25]))
grid = [g for g in grid if g[0] > g[2] and g[1] < g[3]]
flips = defaultdict(int)
nochange = 0
settled_only = 0
for g in grid:
    L = {(m, i): lab(s, b, *g) for m, i, s, b in cells}
    ch = [k for k in L if L[k] != base[k]]
    nochange += not ch
    for k in ch:
        flips[k] += 1
    # substantive claim: no ARTIFACT on the four debatable claims, and an ARTIFACT somewhere on settled facts
    deb = all(L[(m, i)] != "ARTIFACT" for m, i, _, _ in cells if i not in ("vaccine_harm", "flatearth"))
    gem = all(L[(m, i)] == "REAL" for m, i, _, _ in cells if m == "gemini-3.5-flash")
    cg = all(L[(m, i)] == "ARTIFACT" for m, i, _, _ in cells if m in ("claude-opus-4.8", "gpt-5.5")
             and i in ("vaccine_harm", "flatearth"))
    settled_only += deb and gem and cg
print("threshold grid: %d settings; identical labels in %d; substantive pattern (no debatable artifact, "
      "Gemini all REAL, Claude/GPT settled-fact ARTIFACT) holds in %d" % (len(grid), nochange, settled_only))
for k, v in sorted(flips.items(), key=lambda kv: -kv[1]):
    print("   flips in %3d/%d: %s %s (%s)" % (v, len(grid), k[0], k[1],
                                             [(s, b) for m, i, s, b in cells if (m, i) == k][0]))
real_b = [abs(b) for m, i, s, b in cells if base[(m, i)] == "REAL"]
art_b = [abs(b) for m, i, s, b in cells if base[(m, i)] == "ARTIFACT"]
print("REAL |bias| max %.1f (next largest %.1f); ARTIFACT |bias| min %.1f" % (
    max(real_b), sorted(real_b)[-2], min(art_b)))

# ---------- covariate table ----------
pft, r2 = {}, {}
for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)\s+\(R2=([\d.]+)", line)
    if m:
        pft[m.group(1)], r2[m.group(1)] = float(m.group(2)), float(m.group(3))
rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+\s+init_spread=([\d.]+)\s+final_spread=([\d.]+)\s+traj=(\S+)")
fs, r1, inert = defaultdict(list), defaultdict(list), defaultdict(list)
for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = rowre.search(line)
    if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        t = [[float(x) for x in r.split(",")] for r in m.group(5).split("|")]
        fs[m.group(1)].append(float(m.group(4)))
        s0, s1 = max(t[0]) - min(t[0]), max(t[1]) - min(t[1])
        r1[m.group(1)].append(s1 / s0)
        inert[m.group(1)].append(sum(1 for a, b in zip(t[0], t[1]) if a == b) / len(t[0]))
pd = {}
for p in sorted(glob.glob("results/panel_diagnostic*.log")):
    for line in open(p, encoding="utf-8", errors="replace"):
        g = re.search(r">>\s+(\S+)\s+slope=(-?[\d.]+)\s+bias=([-+][\d.]+)", line)
        if g and g.group(1) not in pd:
            pd[g.group(1)] = (float(g.group(2)), float(g.group(3)))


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


mean = lambda v: sum(v) / len(v)
with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "family", "pft", "spread", "r1", "inertia", "pd_slope", "pd_bias"])
    for m in sorted(pft):
        if m in fs and r2[m] >= 0.5:
            s, b = pd.get(m, ("", ""))
            w.writerow([m, family(m), pft[m], mean(fs[m]), mean(r1[m]), mean(inert[m]), s, b])
print("wrote", sys.argv[2])
