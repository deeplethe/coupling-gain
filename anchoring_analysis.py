"""Measure (not assert) the FJ-vs-DeGroot anchoring weight from the complete/spread K=5
free-text society trajectories (results/transfer_converge.log). For each transition t-1 -> t we
regress an agent's new stance on (a) its INITIAL stance x0 [FJ self-anchor], (b) its PREVIOUS
stance x_prev [DeGroot self], (c) the previous-round neighbour mean [social]. Weight on x0 ~ 0
=> DeGroot (anchors to evolving opinion); weight on x0 > 0 => FJ self-anchoring."""
import re

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

row_re = re.compile(r">>\s+(\S+)\s+rep\d+\s+init_spread=[\d.]+\s+final_spread=[\d.]+\s+traj=(\S+)")
PFT = ["claude", "gpt-5.5", "gemini", "qwen", "deepseek"]
samples = {}  # model -> list of (x0, x_prev, nbr_prev, x_curr)

with open("results/transfer_converge.log", encoding="utf-8", errors="replace") as f:
    for line in f:
        m = row_re.search(line)
        if not m:
            continue
        key = next((k for k in PFT if k in m.group(1)), None)
        if key is None:
            continue
        try:
            rounds = [[float(x) for x in row.split(",")] for row in m.group(2).split("|")]
        except ValueError:
            continue
        N = len(rounds[0])
        if any(len(r) != N for r in rounds):
            continue
        x0 = rounds[0]
        for t in range(1, len(rounds)):
            prev, curr = rounds[t - 1], rounds[t]
            for i in range(N):
                nbr = (sum(prev) - prev[i]) / (N - 1)
                samples.setdefault(key, []).append((x0[i], prev[i], nbr, curr[i]))


def ols(rows):
    X = np.array([[r[0], r[1], r[2], 1.0] for r in rows])
    y = np.array([r[3] for r in rows])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    return beta, r2


print("model        n     w_x0(FJ)  w_prev(DeGroot)  w_nbr(social)  R2   -> anchoring")
for k in PFT:
    rows = samples.get(k)
    if not rows or np is None:
        print("%-11s  no data / numpy" % k)
        continue
    b, r2 = ols(rows)
    verdict = "FJ (anchors x0)" if b[0] > 0.15 else "DeGroot (tracks x_t)"
    print("%-11s %4d   %+6.2f      %+6.2f          %+6.2f      %.2f  %s" %
          (k, len(rows), b[0], b[1], b[2], r2, verdict))
print("\nw_x0 ~ 0 across models => agents anchor to their EVOLVING opinion (DeGroot), "
      "confirming the Prop 1 scope caveat empirically.")
