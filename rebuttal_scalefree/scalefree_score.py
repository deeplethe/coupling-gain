"""Score the scale-free check against scalefree_prereg.md. Run with cwd = emergent-consensus-llm-societies."""
import random
import re
from collections import defaultdict

random.seed(20261025)
PREREG = """qwen/qwen-2.5-7b-instruct mistralai/mistral-large anthropic/claude-haiku-4.5
meta-llama/llama-3.2-3b-instruct google/gemma-2-27b-it mistralai/mistral-small-24b-instruct-2501
qwen/qwen3-14b google/gemma-3-27b-it openai/gpt-4o-mini meta-llama/llama-3.1-70b-instruct""".split()

pft = {}
for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)", line)
    if m:
        pft[m.group(1)] = float(m.group(2))

# Only batches launched with the preregistered K=5 count; the one-rep pilots are excluded.
runs = defaultdict(list)
target = None
for line in open("results/scalefree_society.log", encoding="utf-8", errors="replace"):
    h = re.search(r"== scale-free == .*? target=(\d+)", line)
    if h:
        target = int(h.group(1))
    m = re.search(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+\s+init_spread=([\d.]+)\s+final_spread=([\d.]+)", line)
    if m and target == 5:
        runs[(m.group(1), m.group(2))].append(float(m.group(4)))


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


def pear(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    d = (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
    return num / d if d else float("nan")


def spear(x, y):
    return pear(rk(x), rk(y))


def perm_one_sided(x, y, B=20000):
    o = spear(x, y)
    yy = list(y)
    c = sum(1 for _ in range(B) if (random.shuffle(yy) or spear(x, yy)) <= o + 1e-12)
    return (c + 1) / (B + 1)


print("%-45s %-26s %7s %5s  %s" % ("model", "cond", "p_ft", "reps", "final spreads -> mean"))
table = {}
for (m, c), v in sorted(runs.items(), key=lambda kv: -pft.get(kv[0][0], 0)):
    table[(m, c)] = sum(v) / len(v)
    print("%-45s %-26s %+7.3f %5d  %s -> %.1f" % (m, c, pft.get(m, float("nan")), len(v),
                                                 ",".join("%.0f" % s for s in v), table[(m, c)]))


def score(label, keys):
    keys = [k for k in keys if k[0] in pft and len(runs[k]) >= 3]
    if len(keys) < 4:
        print("\n%s: n=%d, too few to score" % (label, len(keys)))
        return
    x = [pft[k[0]] for k in keys]
    y = [table[k] for k in keys]
    print("\n%s: n=%d  Spearman rho=%+.3f  one-sided perm p=%.4f  Pearson r=%+.3f"
          % (label, len(keys), spear(x, y), perm_one_sided(x, y), pear(x, y)))
    srt = sorted(keys, key=lambda k: -pft[k[0]])
    h = len(srt) // 2
    hi, lo = srt[:h], srt[-h:]
    print("   top-%d p_ft mean spread %.1f vs bottom-%d %.1f -> %s"
          % (h, sum(table[k] for k in hi) / h, h, sum(table[k] for k in lo) / h,
             "separation holds" if sum(table[k] for k in hi) < sum(table[k] for k in lo) else "separation FAILS"))


score("PREREGISTERED (OpenRouter runs only)",
      [k for k in table if k[0] in PREREG and k[1] == "ba/m2/N20"])
score("SiliconFlow runs (provider differs from p_ft measurement; 2 of 4 not preregistered)",
      [k for k in table if k[1].endswith("/siliconflow")])
score("ALL runs pooled (exploratory)", list(table))
