"""Induced polarization: default LLM societies do NOT spontaneously polarize, but a
confirmation-bias prompt induces polarization. Same 2-community network and same
community-separated initial opinions; only the agent system prompt changes.

  DEFAULT agents          -> converge toward the middle (consensus / pluralism)
  CONFIRMATION-BIAS agents -> each community sticks to its side (POLARIZED)

This is the positive counterpart of the "no spontaneous backfire" negative result.
Usage: python induced_polarization.py [model] [N] [rounds]
"""
import sys
import random

import network as net
from society import run_llm_society, spread, community_gap, classify

PROP = "Remote work is better for society than working in an office."

CONFIRM_SYS = (
    "You are a participant in a group discussion about a debatable claim, and you are "
    "STRONGLY COMMITTED to your current opinion. Opinion scale: 0 = completely disagree "
    "with the claim, 100 = completely agree. Give weight ONLY to participants whose "
    "opinion is close to yours; dismiss opinions far from yours as misguided. After "
    "reading the others, give your updated opinion. One short sentence of reasoning, "
    "then end with exactly one line:\nSTANCE: <number 0-100>"
)


def run(model, sys_prompt, n, rounds):
    A, comm = net.sbm_two(n, 0.85, 0.12, seed=3)
    rng = random.Random(7)
    x0 = [max(0.0, min(100.0, rng.gauss(25, 6) if comm[i] == 0 else rng.gauss(75, 6))) for i in range(n)]
    final = run_llm_society(model, A, x0, PROP, rounds=rounds, sys_prompt=sys_prompt, verbose=False)[-1]
    return comm, x0, final


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "deepseek/deepseek-v4-pro"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    print("== Induced polarization ==  model=%s  N=%d  rounds=%d" % (model, n, rounds), flush=True)
    print("(2-community SBM, p_out=0.12; community 0 starts ~25, community 1 starts ~75)\n", flush=True)

    for label, sp in [("DEFAULT agents", None), ("CONFIRMATION-BIAS agents", CONFIRM_SYS)]:
        comm, x0, final = run(model, sp, n, rounds)
        ig, fg = community_gap(x0, comm), community_gap(final, comm)
        ratio = fg / ig if ig else float("nan")
        verdict = "CONVERGES" if ratio < 0.4 else ("FROZEN/POLARIZED" if ratio > 0.75 else "PARTIAL")
        print("%-26s gap %5.1f -> %5.1f  (ratio %.2f, spread %.1f)  -> %s"
              % (label, ig, fg, ratio, spread(final), verdict), flush=True)
    print("\n(default should CONVERGE; confirmation-bias should stay FROZEN/POLARIZED)")


if __name__ == "__main__":
    main()
