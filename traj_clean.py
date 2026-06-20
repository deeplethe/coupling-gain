"""Per-round mean opinion-spread trajectory for the complete/spread/N6 condition, on CLEAN reps
(old logs frozen-filtered; clean log unfiltered) -- for Fig 7."""
import re

ROW = re.compile(r">>\s+(\S+)(?:\s+cond=(\S+))?\s+rep\d+\s+init_spread=[\d.]+\s+final_spread=[\d.]+\s+traj=(\S+)")
MODELS = ["claude", "gpt-5.5", "gemini", "qwen", "deepseek"]


def is_frozen(rounds):
    init = rounds[0]
    if rounds[-1] == init:
        return True
    n = len(init)
    same = sum(1 for r in rounds[1:] for i in range(n) if abs(r[i] - init[i]) < 1e-9)
    tot = (len(rounds) - 1) * n
    return tot and same / tot >= 0.75


def spread(row):
    return max(row) - min(row)


series = {}  # model -> list of per-round spread lists
for path in ["results/transfer_converge_clean.log"]:  # clean-log-only (fails==0 verified)
    verified = True
    try:
        f = open(path, encoding="utf-8", errors="replace")
    except FileNotFoundError:
        continue
    with f:
        for line in f:
            m = ROW.search(line)
            if not m:
                continue
            cond = m.group(2) or "complete/spread/N6"
            if cond != "complete/spread/N6":
                continue
            model = next((k for k in MODELS if k in m.group(1)), None)
            if not model:
                continue
            try:
                rounds = [[float(x) for x in r.split(",")] for r in m.group(3).split("|")]
            except ValueError:
                continue
            if not verified and is_frozen(rounds):
                continue
            series.setdefault(model, []).append([spread(r) for r in rounds])

print("clean per-round mean spread (complete/spread/N6):")
out = {}
for model in MODELS:
    reps = series.get(model, [])
    if not reps:
        print("  %-10s no reps" % model)
        continue
    L = min(len(r) for r in reps)
    mean = [round(sum(r[t] for r in reps) / len(reps), 1) for t in range(L)]
    out[model] = mean
    print("  %-10s n=%d  %s" % (model, len(reps), mean))
print("\nTRAJ_dict =", out)
