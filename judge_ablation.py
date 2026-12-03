"""Judge ablation: is the free-text stance judge an artifact?

The free-text gamma regresses an agent's updated stance on the JUDGED stance of a
natural-language neighbour message, so its x-axis is judge-derived. (Note: p_ft -- the
load-bearing predictor of convergence -- does NOT use the judge in its regression: it
regresses the agent's self-reported stance on the agent's OWN stance, with the five
neighbour messages held fixed across all models. A judge error there is a constant offset
on a shared stimulus and cannot induce a cross-model correlation.)

Two properties of the judge are checked here:
  1. Inter-run reliability (same judge, repeated) -- also visible in
     results/transfer_freetext.log, where independent invocations agree to ~1 point.
  2. Judge-model ablation: do OTHER judges assign the same stances to the same five fixed
     messages? The default judge is openai/gpt-5.5, which is itself one of the measured
     models, so an independent judge check matters.

Usage: py judge_ablation.py            # all judges in JUDGES
       py judge_ablation.py <model>    # one judge
Writes results/judge_ablation.log.
"""
import sys
import statistics

from or_client import chat
from transfer_freetext import NEIGHBORS, JUDGE_SYS, _parse
from jot import jot

LOG = "judge_ablation"
REPS = 3

# openai/gpt-5.5 is the judge used in the paper (kept as the reference row).
JUDGES = [
    "openai/gpt-5.5",              # reference (the judge actually used)
    "anthropic/claude-opus-4.8",
    "google/gemini-2.5-flash",
    "deepseek/deepseek-chat-v3.1",
]


def judge_with(model, msg):
    try:
        t = chat([{"role": "system", "content": JUDGE_SYS},
                  {"role": "user", "content": msg}], model=model, temperature=0)
    except Exception:  # noqa: BLE001
        return None
    return _parse(t)


def run_judge(model):
    jot(LOG, "== judge == %s reps=%d" % (model, REPS))
    out = []
    for i, msg in enumerate(NEIGHBORS):
        vs = [judge_with(model, msg) for _ in range(REPS)]
        vs = [v for v in vs if v is not None]
        if not vs:
            jot(LOG, "  %-28s neighbour#%d: FAILED" % (model, i))
            out.append(float("nan"))
            continue
        m = statistics.mean(vs)
        sd = statistics.pstdev(vs) if len(vs) > 1 else 0.0
        jot(LOG, "  %-28s neighbour#%d: %.1f +/- %.1f (n=%d)" % (model, i, m, sd, len(vs)))
        out.append(m)
    jot(LOG, ">> %-28s conveyed = %s" % (model, ", ".join("%.1f" % v for v in out)))
    return out


def main():
    judges = [a for a in sys.argv[1:] if "/" in a] or JUDGES
    table = {}
    for j in judges:
        table[j] = run_judge(j)
    # cross-judge agreement on each fixed message
    jot(LOG, "== cross-judge agreement (per neighbour message) ==")
    ref = table.get("openai/gpt-5.5")
    worst = 0.0
    for i in range(len(NEIGHBORS)):
        vals = [table[j][i] for j in table if table[j][i] == table[j][i]]
        if len(vals) < 2:
            continue
        spread = max(vals) - min(vals)
        worst = max(worst, spread)
        jot(LOG, "  neighbour#%d: %s  -> spread=%.1f" %
            (i, ", ".join("%.1f" % v for v in vals), spread))
    jot(LOG, ">> worst cross-judge spread on any message = %.1f points (0-100 scale)" % worst)
    if ref:
        for j in table:
            if j == "openai/gpt-5.5":
                continue
            devs = [abs(table[j][i] - ref[i]) for i in range(len(ref))
                    if table[j][i] == table[j][i] and ref[i] == ref[i]]
            if devs:
                jot(LOG, ">> %-28s max |dev| vs reference judge = %.1f" % (j, max(devs)))


if __name__ == "__main__":
    main()
