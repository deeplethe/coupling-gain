"""Bootstrap 95% CI for the pairwise gamma (20 reps/model) from results/gamma_reps.log,
and tidy summaries of the transfer logs. Deterministic seed for reproducibility."""
import re
import random
import statistics

random.seed(20260620)

# --- parse per-rep pairwise gamma ---
rep_re = re.compile(r"^\s*(\S+)\s+rep\d+:\s*gamma=(-?\d+\.\d+)")
by_model = {}
with open("results/gamma_reps.log", encoding="utf-8", errors="replace") as f:
    for line in f:
        m = rep_re.match(line)
        if m:
            by_model.setdefault(m.group(1), []).append(float(m.group(2)))

def boot_ci(xs, B=20000):
    n = len(xs)
    means = []
    for _ in range(B):
        s = [xs[random.randrange(n)] for _ in range(n)]
        means.append(sum(s) / n)
    means.sort()
    lo = means[int(0.025 * B)]
    hi = means[int(0.975 * B)]
    return statistics.mean(xs), lo, hi, n

print("=== pairwise gamma: bootstrap 95% CI (n reps) ===")
order = ["deepseek/deepseek-v4-pro", "qwen/qwen3.7-max", "google/gemini-3.5-flash",
         "openai/gpt-5.5", "anthropic/claude-opus-4.8"]
for mdl in order:
    if mdl in by_model:
        mean, lo, hi, n = boot_ci(by_model[mdl])
        half = (hi - lo) / 2
        print("  %-26s %.3f  [%.3f, %.3f]  (+/-%.3f, n=%d)" % (mdl, mean, lo, hi, half, n))

print("\n=== gamma_freetext / gamma_group / pull (from logs) ===")
for fn, key in [("results/transfer_freetext.log", "gamma_freetext"),
                ("results/transfer_group.log", "gamma_group"),
                ("results/transfer_group.log", "pull_to_centre"),
                ("results/transfer_group_ft.log", "pull_ft")]:
    print("-- %s (%s) --" % (key, fn.split("/")[-1]))
    with open(fn, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith(">>") and key in line:
                print("   " + line.strip())
