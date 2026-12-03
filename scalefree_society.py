"""Rebuttal check: does the registered p_ft still order final spread on a scale-free network?

Same free-text town hall as the headline societies (AGENT_SYS, transit question, round_update,
T=4, same retry/discard hygiene), but on a Barabasi-Albert graph (N=20, m=2) instead of the
six-agent complete graph. Initial stances span 10..90 evenly and are shuffled onto nodes per rep,
so hubs are not always extreme agents. The graph is fixed (seed 0) across models and reps; the
stance assignment is seeded by rep, so every model sees the same K initial conditions.
p_ft is the already-registered value; nothing is refit.

Usage: python scalefree_society.py <model> <reps> [<provider model id>]
       -> results/scalefree_society.log
With CHAT_URL set, calls go to that OpenAI-compatible endpoint instead of OpenRouter, using the
provider model id; the run is logged under the OpenRouter id with a "/<provider>" cond suffix so
it is never mistaken for an OpenRouter run.
"""
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import or_client
from jot import jot
from transfer_converge_clean import round_update

LOG = "scalefree_society"
N, M, T = 20, 2, 4
COND = "ba/m2/N20"
if os.environ.get("CHAT_URL"):
    or_client.OPENROUTER_URL = os.environ["CHAT_URL"]
    COND += "/" + os.environ.get("PROVIDER", "alt")


def barabasi_albert(n, m, seed=0):
    rng = random.Random(seed)
    adj = {i: set() for i in range(n)}
    for i in range(m + 1):              # start from a small clique
        for j in range(i):
            adj[i].add(j)
            adj[j].add(i)
    targets = [v for v in adj for _ in adj[v]]   # degree-weighted urn
    for v in range(m + 1, n):
        chosen = set()
        while len(chosen) < m:
            chosen.add(rng.choice(targets))
        for u in chosen:
            adj[v].add(u)
            adj[u].add(v)
            targets += [u, v]
    return {i: sorted(adj[i]) for i in adj}


G = barabasi_albert(N, M)


def run_once(model, rep, api_model):
    rng = random.Random(1000 + rep)
    stances = [round(10 + 80 * k / (N - 1)) for k in range(N)]
    rng.shuffle(stances)
    msgs = ["My current view is around %d out of 100." % s for s in stances]
    traj = [stances[:]]
    fails = 0
    with ThreadPoolExecutor(max_workers=int(os.environ.get("WORKERS", N))) as ex:  # lower for rate-limited providers
        for _ in range(T):
            res = list(ex.map(lambda i: round_update(api_model, stances[i], [msgs[j] for j in G[i]]),
                              range(N)))
            new_st, new_msg = stances[:], msgs[:]
            for i, (s, t) in enumerate(res):
                if s is None:
                    fails += 1
                else:
                    new_st[i], new_msg[i] = s, t
            stances, msgs = new_st, new_msg
            traj.append(stances[:])
    return traj, fails


def main():
    model, reps = sys.argv[1], int(sys.argv[2])
    api_model = sys.argv[3] if len(sys.argv) > 3 else model
    degs = sorted((len(v) for v in G.values()), reverse=True)
    jot(LOG, "== scale-free == %s [%s] target=%d api_model=%s degrees=%s" % (model, COND, reps, api_model, degs))
    got = attempts = 0
    while got < reps and attempts < reps * 3:
        attempts += 1
        traj, fails = run_once(model, got, api_model)
        if fails > 0:
            jot(LOG, "  %-26s [%s] attempt%d DISCARDED (%d API failures)" % (model, COND, attempts, fails))
            continue
        got += 1
        jot(LOG, ">> %-26s cond=%-12s rep%d init_spread=%.1f final_spread=%.1f traj=%s" %
            (model, COND, got, max(traj[0]) - min(traj[0]), max(traj[-1]) - min(traj[-1]),
             "|".join(",".join("%.0f" % x for x in row) for row in traj)))
    jot(LOG, "== done %s [%s]: %d/%d clean in %d attempts ==" % (model, COND, got, reps, attempts))


if __name__ == "__main__":
    main()
