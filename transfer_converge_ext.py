"""External validity: does p_ft still predict free-text convergence under a DIFFERENT topology
(ring) or a DIFFERENT initialization (asymmetric)? Same town-hall as transfer_converge.py but
with a selectable neighbourhood and init, to break the single complete-graph / symmetric-init
cell that the reviewers flagged.

Usage: python transfer_converge_ext.py <model> <topology: complete|ring> <init: spread|asym> [reps]
"""
import sys

from or_client import chat
from jot import jot
from transfer_freetext import AGENT_SYS, _parse

LOG = "transfer_converge_ext"
INITS = {"spread": [10, 25, 40, 60, 75, 90], "asym": [15, 20, 25, 30, 35, 85]}


def init_stances(N, init):
    base = INITS[init]
    if N <= len(base):
        return base[:N]
    return [round(10 + 80 * k / (N - 1)) for k in range(N)]  # even spread for larger N


def neighbors(i, N, topology):
    if topology == "ring":
        return [(i - 1) % N, (i + 1) % N]
    if topology == "ring2":  # 2-nearest each side (degree 4) -- intermediate density
        return [(i - 2) % N, (i - 1) % N, (i + 1) % N, (i + 2) % N]
    return [j for j in range(N) if j != i]  # complete


def round_update(model, self_stance, nb_msgs, temperature=0.7):
    nb = "\n\n".join('A neighbour says: "%s"' % m for m in nb_msgs)
    u = ('The question: how much of the city budget should go to public transit (0-100)?\n'
         'Your current opinion: %s.\n\n%s\n\n'
         'Reply with 1-2 sentences reacting in your own words, then end with exactly one line:\n'
         'STANCE: <number 0-100>') % (self_stance, nb)
    try:
        t = chat([{"role": "system", "content": AGENT_SYS},
                  {"role": "user", "content": u}], model=model, temperature=temperature)
    except Exception:  # noqa: BLE001
        return None, None
    return _parse(t), (t or "")


def run_once(model, N, T, topology, init):
    stances = init_stances(N, init)
    msgs = ["My current view is around %d out of 100." % s for s in stances]
    traj = [stances[:]]
    for _ in range(T):
        new_st, new_msg = stances[:], msgs[:]
        for i in range(N):
            nb = [msgs[j] for j in neighbors(i, N, topology)]
            s, t = round_update(model, stances[i], nb)
            if s is not None:
                new_st[i] = s
                new_msg[i] = t
        stances, msgs = new_st, new_msg
        traj.append(stances[:])
    return traj


def main():
    model = sys.argv[1]
    topology = sys.argv[2] if len(sys.argv) > 2 else "ring"
    init = sys.argv[3] if len(sys.argv) > 3 else "spread"
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    N = int(sys.argv[5]) if len(sys.argv) > 5 else 6
    T = 4
    cond = "%s/%s/N%d" % (topology, init, N)
    jot(LOG, "== ext converge == %s [%s] reps=%d" % (model, cond, reps))
    for rep in range(reps):
        traj = run_once(model, N, T, topology, init)
        jot(LOG, ">> %-26s cond=%-14s rep%d init_spread=%.1f final_spread=%.1f traj=%s" %
            (model, cond, rep + 1, max(traj[0]) - min(traj[0]),
             max(traj[-1]) - min(traj[-1]),
             "|".join(",".join("%.0f" % x for x in row) for row in traj)))


if __name__ == "__main__":
    main()
