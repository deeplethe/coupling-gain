"""AI review: run-level uncertainty for the prospective round. Two-stage bootstrap: resample the
16 admitted round-2 models, and within each drawn model resample its society runs. Repo root."""
import random
import re
from collections import defaultdict

random.seed(20261027)
NEW = set("""anthropic/claude-sonnet-4.5 anthropic/claude-3-haiku openai/gpt-4o openai/gpt-4o-mini
openai/o3-mini openai/gpt-5 google/gemma-3-12b-it google/gemma-3-4b-it
meta-llama/llama-3.2-3b-instruct meta-llama/llama-3.2-11b-vision-instruct qwen/qwen3-30b-a3b
qwen/qwen3-14b deepseek/deepseek-r1-distill-llama-70b microsoft/wizardlm-2-8x22b
amazon/nova-pro-v1 amazon/nova-lite-v1 perplexity/sonar
nousresearch/hermes-3-llama-3.1-70b""".split())
pft, r2 = {}, {}
for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)\s+\(R2=([\d.]+)", line)
    if m:
        pft[m.group(1)], r2[m.group(1)] = float(m.group(2)), float(m.group(3))
reps = defaultdict(list)
for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)", line)
    if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        reps[m.group(1)].append(float(m.group(3)))
M = sorted(m for m in NEW if m in reps and r2[m] >= 0.5)


def pear(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    d = (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
    return num / d if d else float("nan")


obs = pear([pft[m] for m in M], [sum(reps[m]) / len(reps[m]) for m in M])
print("round 2 admitted n=%d, runs per model %s, r=%+.3f" % (len(M), sorted({len(reps[m]) for m in M}), obs))
for label, models_too in (("runs only", False), ("models and runs", True)):
    bs = []
    for _ in range(20000):
        ms = [random.choice(M) for _ in M] if models_too else M
        y = [sum(random.choice(reps[m]) for _ in reps[m]) / len(reps[m]) for m in ms]
        r = pear([pft[m] for m in ms], y)
        if r == r:
            bs.append(r)
    bs.sort()
    print("  %-16s 95%% CI [%+.2f, %+.2f]" % (label, bs[int(.025 * len(bs))], bs[int(.975 * len(bs))]))
