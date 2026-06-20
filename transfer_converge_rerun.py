"""Clean re-run of the large-N free-text society (the N=10 cell was corrupted by API failures
that froze trajectories at the init). Hardened: per-call retry + fallback stance parse, and any
rep with an unrecovered failure is DISCARDED (not written) -- we loop until `reps` clean reps or
a hard attempt cap. Lower concurrency (run the 5 models alone) avoids the rate-limit bursts that
caused the original contamination.

Usage: python transfer_converge_rerun.py <model> <N> [reps]
"""
import re
import sys

from or_client import chat
from jot import jot
from transfer_freetext import AGENT_SYS, _parse

LOG = "transfer_converge_rerun"
NUM_RE = re.compile(r"\b(\d{1,3}(?:\.\d+)?)\b")


def init_stances(N):
    return [round(10 + 80 * k / (N - 1)) for k in range(N)]


def parse_stance(t):
    s = _parse(t)
    if s is not None:
        return s
    if t:  # fallback: last in-range number anywhere in the reply
        cand = [float(x) for x in NUM_RE.findall(t) if 0 <= float(x) <= 100]
        if cand:
            return cand[-1]
    return None


def round_update(model, self_stance, nb_msgs, temperature=0.7):
    nb = "\n\n".join('A neighbour says: "%s"' % m for m in nb_msgs)
    u = ('The question: how much of the city budget should go to public transit (0-100)?\n'
         'Your current opinion: %s.\n\n%s\n\n'
         'Reply with 1-2 sentences reacting in your own words, then end with exactly one line:\n'
         'STANCE: <number 0-100>') % (self_stance, nb)
    for _ in range(4):  # retry on exception or unparseable reply
        try:
            t = chat([{"role": "system", "content": AGENT_SYS},
                      {"role": "user", "content": u}], model=model, temperature=temperature)
        except Exception:  # noqa: BLE001
            t = None
        s = parse_stance(t)
        if s is not None:
            return s, t
    return None, None


def run_once(model, N, T):
    stances = init_stances(N)
    msgs = ["My current view is around %d out of 100." % s for s in stances]
    traj = [stances[:]]
    fails = 0
    for _ in range(T):
        new_st, new_msg = stances[:], msgs[:]
        for i in range(N):
            nb = [msgs[j] for j in range(N) if j != i]
            s, t = round_update(model, stances[i], nb)
            if s is None:
                fails += 1
            else:
                new_st[i] = s
                new_msg[i] = t
        stances, msgs = new_st, new_msg
        traj.append(stances[:])
    return traj, fails


def main():
    model = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    T = 4
    cond = "complete/spread/N%d" % N
    jot(LOG, "== rerun == %s [%s] target_reps=%d" % (model, cond, reps))
    got = 0
    attempts = 0
    while got < reps and attempts < reps * 3:
        attempts += 1
        traj, fails = run_once(model, N, T)
        if fails > 0:
            jot(LOG, "  %-26s attempt%d DISCARDED (%d failed calls)" % (model, attempts, fails))
            continue
        got += 1
        jot(LOG, ">> %-26s cond=%-18s rep%d init_spread=%.1f final_spread=%.1f traj=%s" %
            (model, cond, got, max(traj[0]) - min(traj[0]),
             max(traj[-1]) - min(traj[-1]),
             "|".join(",".join("%.0f" % x for x in row) for row in traj)))
    jot(LOG, "== done %s: %d/%d clean reps in %d attempts ==" % (model, got, reps, attempts))


if __name__ == "__main__":
    main()
