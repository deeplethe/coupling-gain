"""Audit converge logs for the silent-freeze CONTAMINATION bug: a rep where the API failed
(chat -> None) silently kept stances, so the trajectory is frozen at (or barely moved from) the
init -- a fabricated 'hold'. Flags, per (model, cond): reps whose FINAL round == INIT round
exactly (hard freeze), and reps where >=75% of all per-agent values never changed from init."""
import re

ROW = re.compile(r">>\s+(\S+)(?:\s+cond=(\S+))?\s+rep\d+\s+init_spread=[\d.]+\s+final_spread=[\d.]+\s+traj=(\S+)")
MODELS = ["claude", "gpt-5.5", "gemini", "qwen", "deepseek"]


def audit(path):
    print("\n===== %s =====" % path)
    stats = {}
    try:
        f = open(path, encoding="utf-8", errors="replace")
    except FileNotFoundError:
        print("  (missing)")
        return
    with f:
        for line in f:
            m = ROW.search(line)
            if not m:
                continue
            model = next((k for k in MODELS if k in m.group(1)), m.group(1))
            cond = m.group(2) or "complete/spread/N6"
            try:
                rounds = [[float(x) for x in r.split(",")] for r in m.group(3).split("|")]
            except ValueError:
                continue
            init, final = rounds[0], rounds[-1]
            hard_freeze = (final == init)
            n = len(init)
            # fraction of (round,agent) cells identical to init value
            same = sum(1 for r in rounds[1:] for i in range(n) if abs(r[i] - init[i]) < 1e-9)
            tot = (len(rounds) - 1) * n
            frac_same = same / tot if tot else 0
            soft = frac_same >= 0.75
            d = stats.setdefault((model, cond), [0, 0, 0])
            d[0] += 1
            d[1] += hard_freeze
            d[2] += soft
    print("  model        cond                      reps  hard_frozen  soft(>=75%% static)")
    for (model, cond), (tot, hard, soft) in sorted(stats.items(), key=lambda x: (x[0][1], x[0][0])):
        flag = "  <-- CONTAMINATED" if hard or soft else ""
        print("  %-11s %-24s  %3d   %3d         %3d%s" % (model, cond, tot, hard, soft, flag))


audit("results/transfer_converge.log")
audit("results/transfer_converge_ext.log")
