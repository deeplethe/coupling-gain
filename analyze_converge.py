"""Parse results/transfer_converge.log -> per-model mean final_spread, mean trajectory,
held-out verdict vs the p_ft prediction."""
import re

PFT = {"deepseek": 0.013, "gpt-5.5": 0.215, "claude": 0.223, "gemini": 0.006, "qwen": 0.000}
PRED = {m: ("converge" if p >= 0.10 else "hold") for m, p in PFT.items()}

row_re = re.compile(r">>\s+(\S+)\s+rep\d+\s+init_spread=[\d.]+\s+final_spread=([\d.]+)\s+traj=(\S+)")
data = {}
with open("results/transfer_converge.log", encoding="utf-8", errors="replace") as f:
    for line in f:
        m = row_re.search(line)
        if not m:
            continue
        full = m.group(1)
        key = next((k for k in PFT if k in full), full)
        rounds = [[float(x) for x in row.split(",")] for row in m.group(3).split("|")]
        spreads = [max(r) - min(r) for r in rounds]
        data.setdefault(key, {"final": [], "traj": []})
        data[key]["final"].append(float(m.group(2)))
        data[key]["traj"].append(spreads)

print("model       reps  mean_final  pred     observed   match  mean_spread_trajectory")
order = ["claude", "gpt-5.5", "gemini", "qwen", "deepseek"]
match = 0
traj_out = {}
for k in order:
    d = data.get(k)
    if not d:
        print("%-11s MISSING" % k)
        continue
    n = len(d["final"])
    mean_final = sum(d["final"]) / n
    obs = "converge" if mean_final < 30 else ("hold" if mean_final > 50 else "mixed")
    ok = (obs == PRED[k])
    match += ok
    L = min(len(t) for t in d["traj"])
    mtraj = [round(sum(t[r] for t in d["traj"]) / n, 1) for r in range(L)]
    traj_out[k] = mtraj
    print("%-11s %d/5   %6.1f      %-8s %-9s %s    %s" %
          (k, n, mean_final, PRED[k], obs, "OK" if ok else "XX", mtraj))
print("\nHELD-OUT MATCH: %d/5" % match)
print("traj_dict =", traj_out)
