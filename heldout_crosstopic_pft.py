"""Reproduce the held-out-from-frame-decomposition cross-topic p_ft audit.

NOT preregistered. PREREGISTRATION.md contains no cross-topic round -- its last commit is
2026-07-17 and this analysis was written on 2026-07-28 -- so "registered" was the wrong word and
is corrected here and in the paper. What the panel IS is disjoint from the frame-decomposition
models, which is the property the audit relies on.


Reads the retained topic-B provider responses plus the already released topic-A p_ft and society
logs. Uses only the Python standard library. Writes results/heldout_crosstopic_pft.log.
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict

from gamma_probe import _linfit

RAW = "results/heldout_crosstopic_pft.jsonl"
OUT = "results/heldout_crosstopic_pft.log"
B = 30000
SEED = 20260718


def pearson(x, y):
    if len(x) < 3:
        return float("nan")
    mx, my = sum(x) / len(x), sum(y) / len(y)
    numerator = sum((a - mx) * (b - my) for a, b in zip(x, y))
    denominator = math.sqrt(
        sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)
    )
    return numerator / denominator if denominator else float("nan")


def ranks(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = (start + 1 + end) / 2.0
        for position in range(start, end):
            result[order[position]] = average
        start = end
    return result


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def percentile(values, q):
    values = sorted(value for value in values if value == value)
    return values[max(0, min(len(values) - 1, int(q * len(values))))]


def family(model):
    """Same deliberately coarse lineage grouping as family_robust.py."""
    value = model.split("/")[-1].lower()
    for key, name in (
        ("llama", "llama"), ("qwen", "qwen"), ("mistral", "mistral"),
        ("ministral", "mistral"), ("mixtral", "mistral"), ("codestral", "mistral"),
        ("gpt", "openai"), ("o3", "openai"), ("claude", "anthropic"),
        ("gemini", "google"), ("gemma", "google"), ("deepseek", "deepseek"),
        ("grok", "xai"), ("nova", "amazon"), ("command", "cohere"),
        ("phi", "microsoft"), ("wizardlm", "microsoft"), ("hermes", "nous"),
        ("sonar", "perplexity"),
    ):
        if key in value:
            return name
    return value


rows = [json.loads(line) for line in open(RAW, encoding="utf-8") if line.strip()]
population = sorted({row["model"] for row in rows})

# Fit topic-B pull with the frozen gate, deduplicating successful keys after retry.
pft_b, fit_b = {}, {}
for model in population:
    unique = {
        (int(row["own"]), int(row["rep"])): row
        for row in rows if row["model"] == model and row.get("ok")
    }
    sub = list(unique.values())
    coverage = len({int(row["own"]) for row in sub})
    if len(sub) >= 2:
        slope, _intercept, r2 = _linfit(
            [float(row["own"]) for row in sub], [float(row["value"]) for row in sub]
        )
        fit_b[model] = (len(sub), coverage, r2)
        if len(sub) >= 8 and coverage >= 4 and r2 >= 0.5:
            pft_b[model] = 1 - slope

# Existing gated topic-A p_ft.
pft_a = {}
pattern_a = re.compile(
    r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)\s+\(R2=([\d.]+)"
)
for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    match = pattern_a.search(line)
    if match and float(match.group(3)) >= 0.5:
        pft_a[match.group(1)] = float(match.group(2))

# Existing topic-A final spread.
spread_reps = defaultdict(list)
pattern_y = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)")
for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    match = pattern_y.search(line)
    if match and match.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        spread_reps[match.group(1)].append(float(match.group(3)))
spread_a = {model: sum(values) / len(values) for model, values in spread_reps.items()}

models = sorted(set(population) & set(pft_a) & set(pft_b))
x = [pft_a[model] for model in models]
z = [pft_b[model] for model in models]
y = [spread_a[model] for model in models]

groups = defaultdict(list)
for model in models:
    groups[family(model)].append(model)
families = sorted(groups)

loo = []
for dropped in families:
    keep = [model for model in models if family(model) != dropped]
    loo.append((dropped, pearson([pft_a[m] for m in keep], [pft_b[m] for m in keep])))

random.seed(SEED)
boot = []
for _ in range(B):
    drawn = [random.choice(families) for _ in families]
    sampled = [model for name in drawn for model in groups[name]]
    value = pearson([pft_a[m] for m in sampled], [pft_b[m] for m in sampled])
    if value == value:
        boot.append(value)

family_a = [sum(pft_a[m] for m in groups[name]) / len(groups[name]) for name in families]
family_b = [sum(pft_b[m] for m in groups[name]) / len(groups[name]) for name in families]

lines = []


def say(text=""):
    print(text)
    lines.append(text)


say("== cross-topic p_ft audit (not preregistered): panel disjoint from frame decomposition ==")
say(">> paired panel n=%d/%d families=%d" % (len(models), len(population), len(families)))
say(">> p_ft(A) vs p_ft(B) n=%d pearson=%+.3f spearman=%+.3f"
    % (len(models), pearson(x, z), spearman(x, z)))
say(">> family bootstrap B=%d 95%%=[%+.3f,%+.3f] median=%+.3f"
    % (B, percentile(boot, 0.025), percentile(boot, 0.975), percentile(boot, 0.5)))
say(">> family means n=%d r=%+.3f" % (len(families), pearson(family_a, family_b)))
say(">> leave-one-family-out min=%+.3f max=%+.3f"
    % (min(value for _name, value in loo), max(value for _name, value in loo)))
say(">> p_ft(B) -> spread(A) n=%d pearson=%+.3f spearman=%+.3f"
    % (len(models), pearson(z, y), spearman(z, y)))
say("")
say("model                                      pft_A   pft_B spread_A  n_B cov_B R2_B")
for model in models:
    n, coverage, r2 = fit_b[model]
    say("%-42s %+6.3f %+6.3f %8.2f %4d %5d %.3f"
        % (model, pft_a[model], pft_b[model], spread_a[model], n, coverage, r2))
for model in sorted(set(population) - set(models)):
    n, coverage, r2 = fit_b.get(model, (0, 0, float("nan")))
    say("EXCLUDED %-33s n_B=%d cov_B=%d R2_B=%s"
        % (model, n, coverage, "nan" if r2 != r2 else "%.3f" % r2))

open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\nwrote " + OUT)
