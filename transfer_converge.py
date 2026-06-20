"""Convergence prediction: does gamma_freetext predict the free-text society's outcome?

Runs an N-agent society that deliberates in NATURAL LANGUAGE over T rounds on the
transit-budget claim (complete graph: each agent sees every other agent's latest message),
recording the stance vector each round. A high-gamma model should converge; a low-gamma model
should preserve spread. The recorded trajectory is overlaid on the FJ prediction (computed
offline from the measured gamma) for the trajectory-fit figure.

Usage: python transfer_converge.py <model> [N] [T] [reps]
"""
import sys
import statistics

from or_client import chat
from jot import jot
from transfer_freetext import AGENT_SYS, _parse

LOG = "transfer_converge"
INIT = [10, 25, 40, 60, 75, 90]  # spread initial stances


def round_update(model, self_stance, neighbor_msgs, temperature=0.7):
    nb = "\n\n".join('A neighbour says: "%s"' % m for m in neighbor_msgs)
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


def run_once(model, N, T):
    stances = INIT[:N]
    msgs = ["My current view is around %d out of 100." % s for s in stances]
    traj = [stances[:]]
    for r in range(T):
        new_st, new_msg = stances[:], msgs[:]
        for i in range(N):
            others = [msgs[j] for j in range(N) if j != i]
            s, t = round_update(model, stances[i], others)
            if s is not None:
                new_st[i] = s
                new_msg[i] = t
        stances, msgs = new_st, new_msg
        traj.append(stances[:])
        jot(LOG, "  %-26s round%d spread=%.1f mean=%.1f [%s]" %
            (model, r + 1, max(stances) - min(stances), statistics.mean(stances),
             ",".join("%.0f" % x for x in stances)))
    return traj


def main():
    model = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    T = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    jot(LOG, "== converge == %s N=%d T=%d reps=%d" % (model, N, T, reps))
    for rep in range(reps):
        traj = run_once(model, N, T)
        jot(LOG, ">> %-26s rep%d init_spread=%.1f final_spread=%.1f traj=%s" %
            (model, rep + 1, max(traj[0]) - min(traj[0]),
             max(traj[-1]) - min(traj[-1]),
             "|".join(",".join("%.0f" % x for x in row) for row in traj)))


if __name__ == "__main__":
    main()
