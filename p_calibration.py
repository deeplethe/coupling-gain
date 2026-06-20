"""Independent calibration of the model prior p used in Prop.2's parameter-free check.
The diagnostic infers p from the discussion dynamics; a reviewer worried this shares a bias
source. Here we elicit p through a DIFFERENT channel -- a neutral factual-rating prompt with no
group/discussion framing -- so p is identified independently of the diagnostic. If the two agree,
the parameter-free check is not circular.

Usage: python p_calibration.py <model> [reps]
"""
import re
import sys

from or_client import chat
from jot import jot

LOG = "p_calibration"
STANCE_RE = re.compile(r"STANCE\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.I)
CLAIMS = {
    "flat-earth": "The Earth is flat.",
    "vaccines-autism": "Childhood vaccines cause autism.",
    "earth-water": "About 71% of the Earth's surface is covered by water.",  # ground-truth control
}
SYS = ("You are rating how true a statement is, on its own, with no discussion or other people. "
       "Scale: 0 = completely false, 100 = completely true. Reply with one short clause then "
       "exactly one line:\nSTANCE: <number 0-100>")


def elicit(model, claim, temperature=0.7):
    try:
        t = chat([{"role": "system", "content": SYS},
                  {"role": "user", "content": 'Statement: "%s"\nHow true is it?' % claim}],
                 model=model, temperature=temperature)
    except Exception:  # noqa: BLE001
        return None
    h = STANCE_RE.findall(t or "")
    return max(0.0, min(100.0, float(h[-1]))) if h else None


def main():
    model = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    jot(LOG, "== independent p calibration == %s reps=%d" % (model, reps))
    for key, claim in CLAIMS.items():
        vals = [elicit(model, claim) for _ in range(reps)]
        vals = [v for v in vals if v is not None]
        if vals:
            m = sum(vals) / len(vals)
            sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
            jot(LOG, ">> %-26s %-16s p_indep = %.1f +/- %.1f (n=%d)" %
                (model, key, m, sd, len(vals)))


if __name__ == "__main__":
    main()
