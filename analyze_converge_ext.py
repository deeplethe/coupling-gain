"""Parse results/transfer_converge_ext.log -> per (model, cond) mean final_spread, classify
converge/hold, held-out match rate vs the p_ft prediction, separately per condition."""
import re

PFT = {"deepseek": 0.013, "gpt-5.5": 0.215, "claude": 0.223, "gemini": 0.006, "qwen": 0.000}
PRED = {m: ("converge" if p >= 0.10 else "hold") for m, p in PFT.items()}

row_re = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+\s+init_spread=[\d.]+\s+final_spread=([\d.]+)")
data = {}
with open("results/transfer_converge_ext.log", encoding="utf-8", errors="replace") as f:
    for line in f:
        m = row_re.search(line)
        if not m:
            continue
        key = next((k for k in PFT if k in m.group(1)), m.group(1))
        cond = m.group(2)
        data.setdefault(cond, {}).setdefault(key, []).append(float(m.group(3)))

order = ["claude", "gpt-5.5", "gemini", "qwen", "deepseek"]
for cond in sorted(data):
    print("\n=== cond = %s ===" % cond)
    print("model       reps mean_final pred      observed  match")
    match = tot = 0
    for k in order:
        xs = data[cond].get(k)
        if not xs:
            print("%-11s MISSING" % k)
            continue
        mf = sum(xs) / len(xs)
        obs = "converge" if mf < 30 else ("hold" if mf > 50 else "mixed")
        ok = (obs == PRED[k])
        match += ok
        tot += 1
        print("%-11s %d/5  %6.1f    %-8s %-8s %s" % (k, len(xs), mf, PRED[k], obs, "OK" if ok else "XX"))
    print("HELD-OUT MATCH (%s): %d/%d" % (cond, match, tot))
