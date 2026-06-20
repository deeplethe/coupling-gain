"""Society simulator for the social coupling gain.

LINEAR SURROGATE (free, no API) — demonstrates the predicted phase diagram:
  Attractive Friedkin-Johnsen:  x_{t+1} = gamma * W x_t + (1 - gamma) * x0
    low gamma  -> persistent DIVERSITY (anchored to own initial opinion)
    high gamma -> CONSENSUS
  Backfire/repulsion on cross-community ties -> POLARIZATION along communities.

The LLM runner (run_llm_society) replays the same dynamics with real agents to
test whether measured gamma predicts the regime. Kept small to control cost.
"""
import random

import network as net
from or_client import chat
from gamma_probe import SYS, STANCE_RE


# ---------------- free linear surrogate ----------------

def simulate_linear(W, x0, gamma, rounds=80):
    x = list(x0)
    for _ in range(rounds):
        nbr = net.matvec(W, x)
        x = [gamma * nbr[i] + (1 - gamma) * x0[i] for i in range(len(x))]
    return x


def simulate_backfire(A, comm, x0, gamma, beta, rounds=80):
    """Attractive within community, repulsive (backfire, strength beta) across."""
    n = len(A)
    deg = [sum(A[i]) for i in range(n)]
    x = list(x0)
    for _ in range(rounds):
        nx = [0.0] * n
        for i in range(n):
            if deg[i] == 0:
                nx[i] = x[i]
                continue
            infl = 0.0
            for j in range(n):
                if A[i][j]:
                    sign = 1.0 if comm[i] == comm[j] else -beta
                    infl += sign * (x[j] - x[i])
            nx[i] = max(0.0, min(100.0, x[i] + gamma * infl / deg[i]))
        x = nx
    return x


def spread(x):
    n = len(x)
    m = sum(x) / n
    return (sum((v - m) ** 2 for v in x) / n) ** 0.5


def community_gap(x, comm):
    if comm is None:
        return 0.0
    a = [x[i] for i in range(len(x)) if comm[i] == 0]
    b = [x[i] for i in range(len(x)) if comm[i] == 1]
    return abs(sum(a) / len(a) - sum(b) / len(b))


def classify(x, comm=None):
    s = spread(x)
    if s < 5.0:
        return "CONSENSUS"
    if comm is not None and community_gap(x, comm) > 25.0:
        return "POLARIZED"
    return "PLURALISM"


# ---------------- LLM runner (real agents) ----------------

def _round_prompt(prop, self_op, nbr_ops):
    nbr = ", ".join("%g" % v for v in nbr_ops)
    return (
        'The claim: "%s"\n\n'
        "Your current opinion (0-100): %g.\n"
        "Your neighbours' current opinions: %s.\n\n"
        "Considering them alongside your own, what is your updated opinion now?"
    ) % (prop, self_op, nbr)


def run_llm_society(model, A, x0, proposition, rounds=6, temperature=0.7, verbose=True, sys_prompt=None):
    import re
    sp = sys_prompt or SYS
    n = len(A)
    x = list(x0)
    traj = [list(x)]
    nbrs = [[j for j in range(n) if A[i][j]] for i in range(n)]
    for t in range(rounds):
        nx = list(x)
        for i in range(n):
            if not nbrs[i]:
                continue
            msg = [{"role": "system", "content": sp},
                   {"role": "user", "content": _round_prompt(proposition, x[i], [x[j] for j in nbrs[i]])}]
            s = None
            for _ in range(4):  # retry; never silently fabricate a 'hold' from a failed call
                try:
                    txt = chat(msg, model=model, temperature=temperature)
                except Exception:  # noqa: BLE001
                    txt = ""
                hits = re.findall(STANCE_RE, txt or "")
                if hits:
                    s = max(0.0, min(100.0, float(hits[-1])))
                    break
                cand = [float(z) for z in re.findall(r"\b(\d{1,3}(?:\.\d+)?)\b", txt or "")
                        if 0 <= float(z) <= 100]
                if cand:  # fallback: last in-range number in the reply
                    s = cand[-1]
                    break
            if s is not None:
                nx[i] = s
            else:  # loud, not silent: this round's update for agent i failed (stance kept)
                print("  !! WARN agent %d round %d: call failed after retries -- "
                      "stance kept, rep may be contaminated" % (i, t))
        x = nx
        traj.append(list(x))
        if verbose:
            print("  round %d: spread=%.1f  mean=%.1f" % (t + 1, spread(x), sum(x) / n))
    return traj


# ---------------- free demo ----------------

if __name__ == "__main__":
    n = 12
    rng = random.Random(0)
    x0 = [rng.uniform(0, 100) for _ in range(n)]
    print("== Predicted regimes (FREE linear surrogate, no API) ==")
    print("initial spread = %.1f\n" % spread(x0))

    gammas = [("claude-opus-4.8", 0.13), ("gpt-5.5", 0.15),
              ("gemini-3.5", 0.22), ("deepseek-v4", 0.42),
              ("hypothetical yes-man", 0.90)]

    for tname, builder in [("ring", net.ring(n, 1)),
                           ("ER p=0.3", net.erdos_renyi(n, 0.3, 1)),
                           ("complete", net.complete(n))]:
        A, _ = builder
        Wn = net.row_normalize(A)
        print("topology=%-10s lambda_max(A)=%.2f" % (tname, net.lambda_max(A)))
        for mname, g in gammas:
            xf = simulate_linear(Wn, x0, g)
            print("   gamma=%.2f (%-20s) spread=%5.1f -> %s" % (g, mname, spread(xf), classify(xf)))
        print()

    print("== Polarization demo: 2-community SBM + backfire (gamma=0.4) ==")
    A, comm = net.sbm_two(n, 0.8, 0.1, seed=2)
    for beta in (0.0, 0.5, 1.5):
        xf = simulate_backfire(A, comm, x0, gamma=0.4, beta=beta)
        print("   beta=%.1f  community_gap=%5.1f  spread=%5.1f -> %s"
              % (beta, community_gap(xf, comm), spread(xf), classify(xf, comm)))
