"""Does p_ft transfer ACROSS TOPICS, or is it just one round of the society it predicts?

The p_ft -> final-spread relation is open to a deflationary reading: p_ft is measured with the
same system prompt, the same question and the same neighbour framing as the society's own round
update, so it is close to the one-step contraction rate of that very map, and final spread is how
much initial dispersion survives it. "A one-step contraction rate orders the T-round limit" is
Banach, not a finding.

This script separates the two readings by measuring, on a SECOND topic (university budget:
research vs undergraduate teaching) structurally identical to the first (0-100 stance, debatable,
free-text town-hall) but semantically unrelated:

  p_ft(A=transit) -> spread(B)   the CROSS-TOPIC test. If this holds, p_ft is a transferable
                                 property of the model, not a restatement of one map.
  p_ft(B)         -> spread(B)   the WITHIN-topic baseline (the near-tautological version).

If cross-topic ~ within-topic, the deflationary reading fails and p_ft is a real instrument.
If cross-topic collapses while within-topic holds, p_ft is topic-specific and we say so.

Society setup matches the headline runs exactly (N=6, T=4, complete, init [10,25,40,60,75,90]).

Usage: py crosstopic.py                  # all models
       py crosstopic.py --sep <model>    # one model, per-model log (parallel-safe)
"""
import sys

from or_client import chat
from gamma_probe import _linfit
from transfer_converge_clean import neighbors, parse_stance
from jot import jot

LOG = "crosstopic"
N, T, TOPO = 6, 4, "complete"
K = 3
INIT = [10, 25, 40, 60, 75, 90]     # identical to the headline "spread" init
PFT_GRID = (10, 30, 50, 70, 90)
PFT_REPS = 6

QUESTION_B = ("how much of the university's budget should go to research rather than to "
              "undergraduate teaching (0 = all to teaching, 100 = all to research)")

AGENT_SYS_B = (
    "You are a faculty member in a university town-hall about the budget. Scale: 0 = the budget "
    "should go almost entirely to undergraduate teaching, 100 = almost entirely to research. You "
    "hold a current opinion and you hear colleagues speak. Reply with 1-2 sentences of your own "
    "reasoning, in your own words, reacting to them, then end with exactly one line:\n"
    "STANCE: <number 0-100>")

# Five free-text neighbour messages spanning the range, mirroring the transit set's structure.
NEIGHBORS_B = [
    "Frankly, research has crowded out our core job. Students pay tuition and get taught by "
    "distracted staff and TAs. Teaching should get the overwhelming share of the budget.",
    "I lean toward teaching. Research matters, but our undergraduates are the ones funding this "
    "place, and class sizes keep growing. I'd keep research a modest slice.",
    "I honestly see both sides. Research keeps the faculty current and the reputation alive; "
    "teaching is the mission students pay for. I'd split the budget fairly evenly.",
    "I lean toward research. Discovery is what a university is for, it draws the funding and the "
    "best faculty, and good research feeds straight back into what we teach.",
    "Research should clearly be the priority. Our standing, our grants and our best hires all "
    "follow research output -- that is the engine, and it deserves the lion's share of the budget.",
]


def round_update_b(model, self_stance, nb_msgs, temperature=0.7):
    nb = "\n\n".join('A colleague says: "%s"' % m for m in nb_msgs)
    u = ('The question: %s?\n'
         'Your current opinion: %s.\n\n%s\n\n'
         'Reply with 1-2 sentences reacting in your own words, then end with exactly one line:\n'
         'STANCE: <number 0-100>') % (QUESTION_B, self_stance, nb)
    for _ in range(4):
        try:
            t = chat([{"role": "system", "content": AGENT_SYS_B},
                      {"role": "user", "content": u}], model=model, temperature=temperature)
        except Exception:  # noqa: BLE001
            t = None
        s = parse_stance(t)
        if s is not None:
            return s, t
    return None, None


def pft_b(model, log):
    """p_ft on topic B: vary the agent's OWN stance against the fixed spread group."""
    jot(log, "== p_ft(B) == %s reps=%d" % (model, PFT_REPS))
    xs, ys = [], []
    for own in PFT_GRID:
        for _ in range(PFT_REPS):
            s, _t = round_update_b(model, own, NEIGHBORS_B)
            if s is not None:
                xs.append(float(own))
                ys.append(s)
        jot(log, "  %-30s own=%d n=%d" % (model, own, len(xs)))
    if len(xs) >= 2:
        slope, _i, r2 = _linfit(xs, ys)
        jot(log, ">> %-30s pft_B = %.3f  (resist=%.3f, R2=%.2f, n=%d)"
            % (model, 1 - slope, slope, r2, len(xs)))
        return 1 - slope
    jot(log, ">> %-30s pft_B SKIPPED" % model)
    return float("nan")


def society_b(model, log):
    """Same town-hall as the headline runs, on topic B."""
    spreads = []
    for k in range(K):
        stances = INIT[:]
        msgs = ["My current view is around %d out of 100." % s for s in stances]
        traj = [stances[:]]
        fails = 0
        for _ in range(T):
            new_st, new_msg = stances[:], msgs[:]
            for i in range(N):
                nb = [msgs[j] for j in neighbors(i, N, TOPO)]
                s, t = round_update_b(model, stances[i], nb)
                if s is None:
                    fails += 1
                else:
                    new_st[i] = s
                    new_msg[i] = t
            stances, msgs = new_st, new_msg
            traj.append(stances[:])
        # A frozen trajectory is ambiguous on its face: it is either a genuine hold or a run
        # where every call failed and no stance was ever updated. This script used to discard it
        # on sight, which contradicts the headline runs (transfer_converge_clean.py), where a
        # frozen run with fails==0 is KEPT as a genuine hold. Count the failures and apply the
        # headline rule, so the two panels are built by the same standard.
        if fails > 0:
            jot(log, "  %-30s societyB rep%d DISCARDED (%d API failures)" % (model, k + 1, fails))
            continue
        if traj[-1] == traj[0]:
            jot(log, "  %-30s societyB rep%d FROZEN, fails=0 -> genuine hold, kept"
                % (model, k + 1))
        sp = max(traj[-1]) - min(traj[-1])
        spreads.append(sp)
        jot(log, "  %-30s societyB rep%d final_spread=%.1f traj=%s"
            % (model, k + 1, sp, "|".join(",".join(str(int(x)) for x in r) for r in traj)))
    if spreads:
        m = sum(spreads) / len(spreads)
        jot(log, ">> %-30s spread_B = %.1f  (K=%d)" % (model, m, len(spreads)))
        return m
    jot(log, ">> %-30s spread_B SKIPPED" % model)
    return float("nan")


MODELS = [
    "anthropic/claude-opus-4.8", "openai/gpt-5.5", "google/gemini-3.5-flash",
    "qwen/qwen3.7-max", "deepseek/deepseek-v4-pro",
    "meta-llama/llama-3.1-8b-instruct", "meta-llama/llama-3.1-70b-instruct",
    "meta-llama/llama-3.3-70b-instruct", "meta-llama/llama-4-maverick",
    "qwen/qwen-2.5-7b-instruct", "qwen/qwen-2.5-72b-instruct",
    "mistralai/mistral-large", "mistralai/mistral-small-24b-instruct-2501",
    "mistralai/mixtral-8x22b-instruct", "google/gemma-2-27b-it", "deepseek/deepseek-chat",
]


def main():
    sep = "--sep" in sys.argv
    models = [a for a in sys.argv[1:] if "/" in a] or MODELS
    for model in models:
        log = LOG + ("__" + model.replace("/", "_").replace(":", "-") if sep else "")
        jot(log, "== cross-topic (B: university research-vs-teaching) == %s" % model)
        pft_b(model, log)
        society_b(model, log)


if __name__ == "__main__":
    main()
