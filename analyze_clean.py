"""Re-analyse the converge data using ONLY non-frozen (clean) reps -- dropping the API-failure
contaminated reps the audit flagged. Reports clean-n and clean mean final_spread per (model,
cond), and whether the 2-vs-3 yielder/resister separation survives on clean data alone."""
import re

ROW = re.compile(r">>\s+(\S+)(?:\s+cond=(\S+))?\s+rep\d+\s+init_spread=[\d.]+\s+final_spread=([\d.]+)\s+traj=(\S+)")
YIELD = {"claude", "gpt-5.5"}
RES = {"deepseek", "gemini", "qwen3.7"}
MODELS = ["claude", "gpt-5.5", "gemini", "qwen3.7", "deepseek",
          "llama-3.3", "qwen-2.5", "maverick"]


def is_frozen(rounds):
    init = rounds[0]
    if rounds[-1] == init:
        return True
    n = len(init)
    same = sum(1 for r in rounds[1:] for i in range(n) if abs(r[i] - init[i]) < 1e-9)
    tot = (len(rounds) - 1) * n
    return tot and same / tot >= 0.75


clean = {}  # (model,cond) -> [final_spreads of clean reps]
# The hardened-rerun log holds only fails==0 reps (genuine holds included), so it is NOT
# is_frozen-filtered; the two OLD logs lack failure tracking, so frozen reps there are dropped.
for path in ["results/transfer_converge_clean.log"]:  # clean-log-only: all cells fails==0 verified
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
            model = next((k for k in MODELS if k in m.group(1)), m.group(1))
            cond = m.group(2) or "complete/spread/N6"
            try:
                rounds = [[float(x) for x in r.split(",")] for r in m.group(4).split("|")]
            except ValueError:
                continue
            if not verified and is_frozen(rounds):
                continue
            clean.setdefault((model, cond), []).append(float(m.group(3)))

conds = sorted({c for (_, c) in clean})
for cond in conds:
    print("\n=== %s (clean reps only) ===" % cond)
    ys, rs = [], []
    for model in MODELS:
        xs = clean.get((model, cond))
        if not xs:
            print("  %-11s  NO CLEAN REPS" % model)
            continue
        mean = sum(xs) / len(xs)
        (ys if model in YIELD else rs).append((model, mean))
        print("  %-11s n=%d  mean_final=%.1f  %s" %
              (model, len(xs), mean, "yielder" if model in YIELD else "resister"))
    if ys and rs:
        max_y = max(v for _, v in ys)
        min_r = min(v for _, v in rs)
        ok = max_y < min_r
        print("  -> 2-vs-3 separation on clean data: %s (max yielder %.1f vs min resister %.1f)"
              % ("HOLDS" if ok else "BROKEN", max_y, min_r))
    else:
        print("  -> cannot test separation (missing a side)")
