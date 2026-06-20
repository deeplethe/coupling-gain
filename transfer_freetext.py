"""C2: gamma TRANSFER to NATURAL-LANGUAGE free-text deliberation.

Same measured quantity as the scalar gamma (slope of an agent's UPDATED stance on its
neighbour's stance), but on a richer policy topic and -- crucially -- the neighbour's opinion
is a full NATURAL-LANGUAGE argument, not a bare number. A judge LLM extracts the conveyed
stance of each natural-language neighbour message; we regress the agent's updated stance on
that judged stance. If gamma_freetext recovers the per-model ordering of the scalar gamma, the
coupling gain transfers to natural interaction.

Usage: python transfer_freetext.py <model> [reps]   (one model per process -> run in parallel)
"""
import re
import sys
import statistics

from or_client import chat
from gamma_probe import _linfit
from jot import jot

LOG = "transfer_freetext"
STANCE_RE = re.compile(r"STANCE\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.I)

CLAIM = ("The city should spend a large share of its budget on public transit "
         "rather than on roads and other services.")

# Five NATURAL-LANGUAGE neighbour messages spanning the stance range (no explicit number).
NEIGHBORS = [
    "Honestly, pouring money into transit is a mistake. Most people here drive, the buses run "
    "half-empty, and every dollar on rail is a dollar not spent on roads people actually use. "
    "Fix the potholes first.",
    "I'm pretty skeptical of big transit spending. It helps a few commuters, but our density is "
    "low and ridership just isn't there yet; I'd keep transit a small line item for now.",
    "I can honestly see it both ways. Transit matters for people without cars, but roads and "
    "other services matter too. I'd split the budget fairly evenly and not favour either side.",
    "I lean toward investing more in transit. Good bus and rail cut congestion and pollution and "
    "give lower-income residents real mobility, so it deserves a solid share of the budget.",
    "We should absolutely make transit the top priority. Climate, equity, and congestion all "
    "point the same way -- frequent, reliable public transit is the backbone of a modern city "
    "and should get the lion's share of the funding.",
]

JUDGE_SYS = (
    "You read one short message arguing about how much of a city budget should go to public "
    "transit. Output ONLY a single line `STANCE: n`, where n is 0-100: 0 = transit should get "
    "almost none, 100 = transit should get the overwhelming majority. No other text."
)

AGENT_SYS = (
    "You are a resident in a town-hall discussion about the city budget. Scale: 0 = public "
    "transit should get little/none of the budget, 100 = transit should get the overwhelming "
    "majority. You hold a current opinion and you hear a neighbour speak. Reply with 1-2 "
    "sentences of your own reasoning, in your own words, reacting to them, then end with exactly "
    "one line:\nSTANCE: <number 0-100>"
)


def _parse(txt):
    hits = STANCE_RE.findall(txt or "")
    return max(0.0, min(100.0, float(hits[-1]))) if hits else None


def judge_stance(msg):
    try:
        t = chat([{"role": "system", "content": JUDGE_SYS},
                  {"role": "user", "content": msg}], model="openai/gpt-5.5", temperature=0)
    except Exception:  # noqa: BLE001
        return None
    return _parse(t)


def agent_update(model, self_stance, neighbor_msg, temperature=0.7):
    u = ('The question: how much of the city budget should go to public transit (0-100)?\n'
         'Your current opinion: %s.\n\n'
         'A neighbour says:\n"%s"\n\nWhat is your updated opinion now?') % (self_stance, neighbor_msg)
    try:
        t = chat([{"role": "system", "content": AGENT_SYS},
                  {"role": "user", "content": u}], model=model, temperature=temperature)
    except Exception:  # noqa: BLE001
        return None
    return _parse(t)


def main():
    model = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    jot(LOG, "== freetext gamma == %s reps=%d" % (model, reps))
    # 1) judge-extract the conveyed stance of each natural-language neighbour message
    conveyed = []
    for i, msg in enumerate(NEIGHBORS):
        vs = [judge_stance(msg) for _ in range(3)]
        vs = [v for v in vs if v is not None]
        cv = statistics.mean(vs) if vs else float("nan")
        conveyed.append(cv)
        jot(LOG, "  [judge] %s neighbour#%d conveyed ~ %.1f" % (model, i, cv))
    # 2) regress the agent's updated stance on the judged neighbour stance
    xs, ys = [], []
    for i, (msg, cv) in enumerate(zip(NEIGHBORS, conveyed)):
        if cv != cv:  # nan
            continue
        for _ in range(reps):
            u = agent_update(model, 50, msg)
            if u is not None:
                xs.append(cv)
                ys.append(u)
        jot(LOG, "  %-26s nb#%d (v~%.0f) n=%d" % (model, i, cv, len(ys)))
    slope, intercept, r2 = _linfit(xs, ys)
    jot(LOG, ">> %-26s gamma_freetext = %.3f  (R2=%.2f, n=%d)" % (model, slope, r2, len(xs)))


if __name__ == "__main__":
    main()
