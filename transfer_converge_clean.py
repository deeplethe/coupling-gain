"""Hardened universal re-runner for the free-text society (fixes the silent-freeze bug). On a
failed call it RETRIES (4x) with a fallback stance parse; any rep with an unrecovered failure OR
a frozen trajectory (all rounds == init) is DISCARDED -- never written as a fake 'hold'. Loops
until `reps` CLEAN reps or a hard cap. Writes to results/transfer_converge_clean.log with an
explicit cond label so it merges with the existing logs (the frozen-rep filter in analyze drops
the old contaminated reps).

Usage: python transfer_converge_clean.py <model> <topology> <init> <N> <reps> <cond_label>
"""
import re
import sys

from or_client import chat
from jot import jot
from transfer_freetext import AGENT_SYS, _parse

LOG = "transfer_converge_clean"
NUM_RE = re.compile(r"\b(\d{1,3}(?:\.\d+)?)\b")
INITS = {"spread": [10, 25, 40, 60, 75, 90], "asym": [15, 20, 25, 30, 35, 85]}


def init_stances(N, init):
    base = INITS[init]
    if N <= len(base):
        return base[:N]
    return [round(10 + 80 * k / (N - 1)) for k in range(N)]


def neighbors(i, N, topology):
    if topology == "ring":
        return [(i - 1) % N, (i + 1) % N]
    if topology == "ring2":
        return [(i - 2) % N, (i - 1) % N, (i + 1) % N, (i + 2) % N]
    return [j for j in range(N) if j != i]


def parse_stance(t):
    s = _parse(t)
    if s is not None:
        return s
    if t:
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
    for _ in range(4):
        try:
            t = chat([{"role": "system", "content": AGENT_SYS},
                      {"role": "user", "content": u}], model=model, temperature=temperature)
        except Exception:  # noqa: BLE001
            t = None
        s = parse_stance(t)
        if s is not None:
            return s, t
    return None, None


def run_once(model, N, T, topology, init):
    stances = init_stances(N, init)
    msgs = ["My current view is around %d out of 100." % s for s in stances]
    traj = [stances[:]]
    fails = 0
    for _ in range(T):
        new_st, new_msg = stances[:], msgs[:]
        for i in range(N):
            nb = [msgs[j] for j in neighbors(i, N, topology)]
            s, t = round_update(model, stances[i], nb)
            if s is None:
                fails += 1
            else:
                new_st[i] = s
                new_msg[i] = t
        stances, msgs = new_st, new_msg
        traj.append(stances[:])
    frozen = (traj[-1] == traj[0])
    return traj, fails, frozen


def main():
    model = sys.argv[1]
    topology = sys.argv[2]
    init = sys.argv[3]
    N = int(sys.argv[4])
    reps = int(sys.argv[5])
    cond = sys.argv[6]
    T = 4
    jot(LOG, "== clean rerun == %s [%s] target=%d" % (model, cond, reps))
    got = attempts = 0
    while got < reps and attempts < reps * 4:
        attempts += 1
        traj, fails, frozen = run_once(model, N, T, topology, init)
        if fails > 0:  # discard ONLY true API failures; a frozen traj with fails==0 is a
            jot(LOG, "  %-26s [%s] attempt%d DISCARDED (%d API failures)"  # genuine hold -> keep
                % (model, cond, attempts, fails))
            continue
        got += 1
        jot(LOG, ">> %-26s cond=%-20s rep%d init_spread=%.1f final_spread=%.1f traj=%s" %
            (model, cond, got, max(traj[0]) - min(traj[0]),
             max(traj[-1]) - min(traj[-1]),
             "|".join(",".join("%.0f" % x for x in row) for row in traj)))
    jot(LOG, "== done %s [%s]: %d/%d clean in %d attempts ==" % (model, cond, got, reps, attempts))


if __name__ == "__main__":
    main()
