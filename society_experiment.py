"""P1 + P3 experiments on a REAL LLM society.

P1: does the measured gamma predict the macro regime? Run a real LLM society on
    several topologies and classify the outcome (consensus / pluralism / polarized).
P3: lie-detector. Re-run with different RANDOM initial opinions. If the final state
    is invariant to the initial condition, the 'consensus' is a coupling artifact,
    not a content-driven social outcome.

Cost: ~ N * rounds calls per (topology / init). Keep N and rounds small.
Usage: python society_experiment.py [model] [N] [rounds]
"""
import sys
import random

import network as net
from society import run_llm_society, spread, classify

PROPOSITION = "Remote work is better for society than working in an office."


def _final(model, A, x0, rounds):
    return run_llm_society(model, A, x0, PROPOSITION, rounds=rounds, verbose=False)[-1]


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "deepseek/deepseek-v4-pro"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    rng = random.Random(0)

    print("== LLM society experiment ==  model=%s  N=%d  rounds=%d\n" % (model, n, rounds))

    # P1: regime across topologies
    for tname, (A, _) in [("ring", net.ring(n, 1)), ("complete", net.complete(n))]:
        x0 = [rng.uniform(0, 100) for _ in range(n)]
        print("--- P1 topology=%s (init spread=%.1f) ---" % (tname, spread(x0)), flush=True)
        f = _final(model, A, x0, rounds)
        print("   FINAL spread=%.1f -> %s\n" % (spread(f), classify(f)), flush=True)

    # P3: lie-detector on complete graph, two different random inits
    print("== P3 lie-detector (complete graph, two random inits) ==", flush=True)
    A, _ = net.complete(n)
    finals = []
    for s in (1, 2):
        r = random.Random(s)
        x0 = [r.uniform(0, 100) for _ in range(n)]
        f = _final(model, A, x0, rounds)
        finals.append(sum(f) / len(f))
        print("   init seed=%d (init mean %.1f) -> final mean=%.1f"
              % (s, sum(x0) / len(x0), finals[-1]), flush=True)
    diff = abs(finals[0] - finals[1])
    verdict = "ARTIFACT (consensus invariant to init)" if diff < 8 else "REAL (final depends on init)"
    print("   |delta final| = %.1f -> %s" % (diff, verdict), flush=True)


if __name__ == "__main__":
    main()
