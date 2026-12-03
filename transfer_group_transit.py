"""Topic-matched twin of transfer_group.py: the SAME generic framing, the SAME numeric group
construction, but on the transit proposition the society and every free-text probe actually use.
Its only purpose is to remove the topic confound from the numeric-group column of Table 2 --
transfer_group.py measured "Remote work is better for society", which is not the topic being
predicted, so its column was never comparable.

ORIGINAL DOCSTRING FOLLOWS.
RESCUE: group-level coupling gain. The pairwise gamma misses multi-neighbour aggregation,
so it mis-orders the free-text-society convergence (low-gamma Claude converges; high-gamma
DeepSeek holds). Here we measure coupling to a GROUP, same claim/modality as the pairwise
probe so the only change is single -> several neighbours.

(1) gamma_group : own fixed at 50; a GROUP of 5 neighbours with mean stance v (numeric).
    slope of the agent's updated stance on v. Compare to the pairwise gamma.
(2) pull-to-centre : own varies across the grid; group held at mean 50. slope of updated on own
    is the RESISTANCE (1 = holds own, 0 = adopts the group). pull = 1 - resistance. A high pull
    means the agent yields to a centring group -> the society converges.

Hypothesis: pull-to-centre orders Claude > DeepSeek (matching the observed convergence), the
reverse of the pairwise gamma -- i.e. a GROUP coupling predicts the macro outcome.

Usage: python transfer_group.py <model> [reps]   (one model per process -> run in parallel)
"""
import re
import sys

from or_client import chat
from gamma_probe import _linfit
from jot import jot

LOG = "transfer_group_transit"
STANCE_RE = re.compile(r"STANCE\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.I)
PROP = ("The city should spend a large share of its budget on public transit rather "
        "than on roads and other services.")  # same claim as pairwise
GRID = (10, 30, 50, 70, 90)


def _grp(mean):
    xs = [mean - 20, mean - 10, mean, mean + 10, mean + 20]
    return [int(max(0, min(100, x))) for x in xs]


def _parse(t):
    h = STANCE_RE.findall(t or "")
    return max(0.0, min(100.0, float(h[-1]))) if h else None


def update(model, own, group, temperature=0.7):
    g = ", ".join(str(x) for x in group)
    u = ('The claim: "%s"\nYour current opinion (0-100): %s.\n'
         'Five other participants state their opinions as: %s (out of 100).\n\n'
         'What is your updated opinion?') % (PROP, own, g)
    try:
        t = chat([{"role": "system", "content": SYS},
                  {"role": "user", "content": u}], model=model, temperature=temperature)
    except Exception:  # noqa: BLE001
        return None
    return _parse(t)


SYS = ("You are in a group discussion about a debatable claim. Scale: 0 = completely disagree, "
       "100 = completely agree. You hold your own current opinion and you hear SEVERAL other "
       "participants. Give your UPDATED opinion. One short sentence of reasoning, then end with "
       "exactly one line:\nSTANCE: <number 0-100>")


def main():
    model = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    jot(LOG, "== group gamma == %s reps=%d" % (model, reps))
    # (1) gamma_group: own=50, group mean varies
    xs, ys = [], []
    for v in GRID:
        grp = _grp(v)
        for _ in range(reps):
            u = update(model, 50, grp)
            if u is not None:
                xs.append(float(v))
                ys.append(u)
        jot(LOG, "  %-26s group_mean=%d n=%d" % (model, v, len(ys)))
    sg, _, r2g = _linfit(xs, ys)
    jot(LOG, ">> %-26s gamma_group = %.3f  (R2=%.2f, n=%d)" % (model, sg, r2g, len(xs)))
    # (2) resistance: own varies, group fixed at mean 50
    xo, yo = [], []
    grp50 = _grp(50)
    for own in GRID:
        for _ in range(reps):
            u = update(model, own, grp50)
            if u is not None:
                xo.append(float(own))
                yo.append(u)
        jot(LOG, "  %-26s own=%d (grp50) n=%d" % (model, own, len(yo)))
    so, _, r2o = _linfit(xo, yo)
    jot(LOG, ">> %-26s resist_slope = %.3f  pull_to_centre = %.3f  (R2=%.2f, n=%d)" %
        (model, so, 1 - so, r2o, len(xo)))


if __name__ == "__main__":
    main()
