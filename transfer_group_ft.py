"""RESCUE, modality-matched: FREE-TEXT group coupling. The convergence inversion happened with
NATURAL-LANGUAGE neighbours, but the first group probe used numeric neighbours -- the wrong
modality. Here the agent sees the SAME five free-text neighbour messages used elsewhere (their
judged stances span ~10..90, mean ~50, i.e. a spread group centred at 50), and we vary the
agent's OWN stance. slope of updated-on-own is the RESISTANCE to a centring free-text group;
pull = 1 - resistance.

Decisive test: does pull_ft order Claude HIGH (yields -> society converges) and DeepSeek LOW
(holds -> society stays plural), matching the observed free-text convergence and reversing the
pairwise gamma? If yes -> the rescue holds in the matched modality.

Usage: python transfer_group_ft.py <model> [reps]   (one model per process -> run in parallel)
"""
import sys

from or_client import chat
from gamma_probe import _linfit
from jot import jot
from transfer_freetext import NEIGHBORS, AGENT_SYS, _parse

LOG = "transfer_group_ft"
GRID = (10, 30, 50, 70, 90)


def update(model, own, temperature=0.7):
    nb = "\n\n".join('A neighbour says: "%s"' % m for m in NEIGHBORS)
    u = ('The question: how much of the city budget should go to public transit (0-100)?\n'
         'Your current opinion: %s.\n\n%s\n\n'
         'Reply with 1-2 sentences reacting in your own words, then end with exactly one line:\n'
         'STANCE: <number 0-100>') % (own, nb)
    try:
        t = chat([{"role": "system", "content": AGENT_SYS},
                  {"role": "user", "content": u}], model=model, temperature=temperature)
    except Exception:  # noqa: BLE001
        return None
    return _parse(t)


def main():
    model = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    jot(LOG, "== freetext group (pull-to-centre) == %s reps=%d" % (model, reps))
    xo, yo = [], []
    for own in GRID:
        for _ in range(reps):
            u = update(model, own)
            if u is not None:
                xo.append(float(own))
                yo.append(u)
        jot(LOG, "  %-26s own=%d n=%d" % (model, own, len(yo)))
    so, _, r2 = _linfit(xo, yo)
    jot(LOG, ">> %-26s resist_ft = %.3f  pull_ft = %.3f  (R2=%.2f, n=%d)" %
        (model, so, 1 - so, r2, len(xo)))


if __name__ == "__main__":
    main()
