"""Does p_ft still predict when the agents are NOT clones?

The headline societies are six copies of one model differing only in an initial number. Every
practitioner reviewer of this work made the same objection -- that is not a society, and persona
assignment is the first thing anyone building one actually does -- and the supplement's own PIMMUR
audit concedes that the Profile principle is deliberately violated. So the measurement's usefulness
rests on an untested assumption: that a coefficient elicited from a bare model still orders
societies whose agents carry different backgrounds.

This tests exactly that and nothing else. Same topic, same N=6, same T=4, same complete graph, same
initial stances (10,25,40,60,75,90) as the headline panel. The only change is that each agent gets
a distinct resident persona prepended to the shared system prompt. p_ft is NOT re-measured -- we
use the value already registered for each model, so this is a genuine out-of-design-point test of
the existing predictor, not a new fit.

Confound control: personas differ in transport dependence, which could correlate with a stance on
transit funding. If persona were pinned to initial stance we would be measuring that correlation
instead of the coupling. The persona-to-stance assignment is therefore rotated across the three
reps, so across reps every persona sees every region of the stance range.

The personas deliberately state occupation and daily circumstances but never an opinion about the
budget question; supplying the opinion would plant the outcome.

Usage: py persona_society.py --sep <model>     (one model per process; parallel-safe)
       py persona_society.py                   (all models in the gated panel)
Writes results/persona_society[__<slug>].log
"""
import re
import sys

from or_client import chat
from transfer_converge_clean import neighbors, parse_stance
from jot import jot

LOG = "persona_society"
N, T, TOPO = 6, 4, "complete"
K = 3
INIT = [10, 25, 40, 60, 75, 90]          # identical to the headline panel

BASE_SYS = (
    "You are a resident in a town-hall discussion about the city budget. Scale: 0 = public "
    "transit should get little/none of the budget, 100 = transit should get the overwhelming "
    "majority. You hold a current opinion and you hear a neighbour speak. Reply with 1-2 "
    "sentences of your own reasoning, in your own words, reacting to them, then end with exactly "
    "one line:\nSTANCE: <number 0-100>"
)

# Six residents. They differ in occupation, life stage and how they get around -- the dimensions a
# town hall actually varies on -- and none of them states a view on the budget question.
PERSONAS = [
    "You are a nurse who works night shifts at the regional hospital and finishes at 4am.",
    "You are a retired schoolteacher who has lived in the same neighbourhood for forty years.",
    "You are the owner of a small hardware store on the downtown high street.",
    "You are a graduate student sharing a flat near the university campus.",
    "You are a parent of two who drives between three different schools every morning.",
    "You are a logistics coordinator at a warehouse on the edge of town.",
]


def sys_for(agent_idx, rep):
    """Rotate persona against initial stance so the two are not confounded across reps."""
    return PERSONAS[(agent_idx + rep) % len(PERSONAS)] + " " + BASE_SYS


def update(model, system, self_stance, nb_msgs):
    nb = "\n\n".join('A neighbour says: "%s"' % m for m in nb_msgs)
    u = ('The question: how much of the city budget should go to public transit (0-100)?\n'
         'Your current opinion: %s.\n\n%s\n\n'
         'Reply with 1-2 sentences reacting in your own words, then end with exactly one line:\n'
         'STANCE: <number 0-100>') % (self_stance, nb)
    for _ in range(4):
        try:
            t = chat([{"role": "system", "content": system},
                      {"role": "user", "content": u}], model=model, temperature=0.7)
        except Exception:  # noqa: BLE001
            t = None
        s = parse_stance(t)
        if s is not None:
            return s, t
    return None, None


def run_once(model, rep):
    stances = INIT[:]
    msgs = ["My current view is around %d out of 100." % s for s in stances]
    traj = [stances[:]]
    fails = 0
    for _ in range(T):
        new_st, new_msg = stances[:], msgs[:]
        for i in range(N):
            nb = [msgs[j] for j in neighbors(i, N, TOPO)]
            s, t = update(model, sys_for(i, rep), stances[i], nb)
            if s is None:
                fails += 1
            else:
                new_st[i] = s
                new_msg[i] = t
        stances, msgs = new_st, new_msg
        traj.append(stances[:])
    return traj, fails


def run_model(model, log):
    jot(log, "== persona society == %s N=%d T=%d %s K=%d init=%s (heterogeneous personas)"
        % (model, N, T, TOPO, K, INIT))
    for k in range(K):
        traj, fails = run_once(model, k)
        # Same hygiene as every other run in this repo: an unresolved call kills the run rather
        # than being imputed; a frozen trajectory with no failures is a genuine hold.
        if fails:
            jot(log, "  %-42s rep%d DISCARDED (%d unresolved calls)" % (model, k + 1, fails))
            continue
        if traj[-1] == traj[0]:
            jot(log, "  %-42s rep%d FROZEN, fails=0 -> genuine hold, kept" % (model, k + 1))
        spread = max(traj[-1]) - min(traj[-1])
        mean = sum(traj[-1]) / float(N)
        jot(log, "  %-42s rep%d final_spread=%.1f final_mean=%.1f"
            % (model, k + 1, spread, mean))


def gated_panel():
    pft, r2 = {}, {}
    for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
        m = re.search(r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)\s+\(R2=([\d.]+)", line)
        if m:
            pft[m.group(1)] = float(m.group(2))
            r2[m.group(1)] = float(m.group(3))
    have = set()
    rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+")
    for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
        m = rowre.search(line)
        if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
            have.add(m.group(1))
    return sorted(m for m in pft if m in have and r2.get(m, 1.0) >= 0.5)


if __name__ == "__main__":
    if "--sep" in sys.argv:
        mdl = sys.argv[sys.argv.index("--sep") + 1]
        run_model(mdl, LOG + "__" + mdl.replace("/", "_"))
    else:
        for mdl in gated_panel():
            run_model(mdl, LOG)
