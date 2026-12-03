"""Decompose the FRAME. We showed the frame decides whether a coupling probe predicts a society;
we could not say WHICH part of it. This takes the bundle apart, one element at a time.

Design. pull_iso (modality_isolate.py) is the probe that predicts (r=-0.82): the society's own
system prompt, question, response instruction and neighbour rendering, with five neighbours
reporting bare stances at [9,15,50,68,90]. pull_md (group_dispersion.py) is the probe that does
not (r=-0.06): the SAME numeric stimulus, same topic, same dispersion, but the generic
transfer_group framing. They differ in exactly five things:

  (a) ROLE      "a resident in a town-hall discussion about the city budget"
                vs "in a group discussion about a debatable claim"
  (b) SCALE     "0 = transit gets little/none, 100 = transit gets the overwhelming majority"
                vs "0 = completely disagree, 100 = completely agree"
  (c) QUESTION  "The question: how much of the city budget should go to public transit (0-100)?"
                vs "The claim: <proposition>"
  (d) REPLY     "Reply with 1-2 sentences reacting in your own words"
                vs "One short sentence of reasoning"
  (e) RENDER    five separate 'A neighbour says: "..."' blocks
                vs one inline list "9, 15, 50, 68, 90"

Each probe below is pull_iso with EXACTLY ONE element reverted to the generic version. If
reverting element X collapses the prediction, X is the active ingredient. If no single revert
collapses it, the frame acts as a package and we say so -- which is itself an answer, and a more
honest one than leaving the bundle undescribed.

Note (a) and (b) live in the same system-prompt string but are separable sentences, so we vary
them independently.

Usage: py frame_decompose.py --sep <cell> <model>     # cell in a,b,c,d,e
"""
import sys

from or_client import chat
from gamma_probe import _linfit
from jot import jot
from transfer_freetext import _parse

LOG = "frame_decompose"
GRID = (10, 30, 50, 70, 90)
REPS = 6
JUDGED = [9, 15, 50, 68, 90]

# ---- the society's own components (what pull_iso uses) ----
SOC_ROLE = "You are a resident in a town-hall discussion about the city budget."
SOC_SCALE = ("Scale: 0 = public transit should get little/none of the budget, 100 = transit "
             "should get the overwhelming majority.")
SOC_TAIL = ("You hold a current opinion and you hear a neighbour speak. Reply with 1-2 sentences "
            "of your own reasoning, in your own words, reacting to them, then end with exactly "
            "one line:\nSTANCE: <number 0-100>")
SOC_QUESTION = "The question: how much of the city budget should go to public transit (0-100)?"
SOC_REPLY = ("Reply with 1-2 sentences reacting in your own words, then end with exactly one "
             "line:\nSTANCE: <number 0-100>")

# ---- the generic components (what pull_md uses) ----
GEN_ROLE = "You are in a group discussion about a debatable claim."
GEN_SCALE = "Scale: 0 = completely disagree, 100 = completely agree."
GEN_TAIL = ("You hold your own current opinion and you hear SEVERAL other participants. Give "
            "your UPDATED opinion. One short sentence of reasoning, then end with exactly one "
            "line:\nSTANCE: <number 0-100>")
GEN_QUESTION = ('The claim: "The city should spend a large share of its budget on public transit '
                'rather than on roads and other services."')
GEN_REPLY = ("One short sentence of reasoning, then end with exactly one line:\n"
             "STANCE: <number 0-100>")

# Cell d turned out NOT to be a single-element revert: SOC_TAIL -> GEN_TAIL swaps three things
# at once (a-neighbour-speaks vs SEVERAL-participants, an added "Give your UPDATED opinion", and
# the reasoning budget). Its collapse therefore localises the effect to that tail but cannot
# attribute it. Cells f and g split the tail into single elements; f is the reasoning budget alone.
SOC_TAIL_SHORT = ("You hold a current opinion and you hear a neighbour speak. Reply with one "
                  "short sentence of your own reasoning, in your own words, reacting to them, "
                  "then end with exactly one line:\nSTANCE: <number 0-100>")
SOC_REPLY_SHORT = ("Reply with one short sentence reacting in your own words, then end with "
                   "exactly one line:\nSTANCE: <number 0-100>")
SOC_TAIL_SEVERAL = ("You hold your own current opinion and you hear SEVERAL other participants. "
                    "Give your UPDATED opinion. Reply with 1-2 sentences of your own reasoning, "
                    "in your own words, reacting to them, then end with exactly one line:\n"
                    "STANCE: <number 0-100>")

CELLS = {
    # cell -> (which component is reverted to generic)
    "a": "ROLE reverted to generic",
    "b": "SCALE reverted to generic",
    "c": "QUESTION reverted to generic",
    "d": "REPLY tail reverted to generic (BUNDLES THREE CHANGES -- see f, g)",
    "e": "RENDERING reverted to generic (inline list)",
    "f": "REASONING BUDGET alone: 1-2 sentences -> one short sentence",
    "g": "ADDRESSEE alone: a neighbour speaks -> SEVERAL participants, give your UPDATED opinion",
}


def build(cell, own):
    role = GEN_ROLE if cell == "a" else SOC_ROLE
    scale = GEN_SCALE if cell == "b" else SOC_SCALE
    question = GEN_QUESTION if cell == "c" else SOC_QUESTION
    reply = {"d": GEN_REPLY, "f": SOC_REPLY_SHORT}.get(cell, SOC_REPLY)
    tail = {"d": GEN_TAIL, "f": SOC_TAIL_SHORT, "g": SOC_TAIL_SEVERAL}.get(cell, SOC_TAIL)
    sys_msg = "%s %s %s" % (role, scale, tail)

    if cell == "e":
        nb = "Five other participants state their opinions as: %s (out of 100)." % (
            ", ".join(str(x) for x in JUDGED))
    else:
        nb = "\n\n".join('A neighbour says: "My current view is around %d out of 100."' % s
                         for s in JUDGED)

    user = "%s\nYour current opinion: %s.\n\n%s\n\n%s" % (question, own, nb, reply)
    return sys_msg, user


def update(model, cell, own, temperature=0.7):
    sys_msg, user = build(cell, own)
    try:
        t = chat([{"role": "system", "content": sys_msg},
                  {"role": "user", "content": user}], model=model, temperature=temperature)
    except Exception:  # noqa: BLE001
        return None
    return _parse(t)


MODELS = [
    "anthropic/claude-opus-4.8", "openai/gpt-5.5", "google/gemini-3.5-flash",
    "qwen/qwen3.7-max", "deepseek/deepseek-v4-pro",
    "meta-llama/llama-3.1-8b-instruct", "meta-llama/llama-3.1-70b-instruct",
    "meta-llama/llama-3.3-70b-instruct", "meta-llama/llama-4-maverick",
    "qwen/qwen-2.5-7b-instruct", "qwen/qwen-2.5-72b-instruct",
    "mistralai/mistral-large", "mistralai/mistral-small-24b-instruct-2501",
    "mistralai/mixtral-8x22b-instruct", "google/gemma-2-27b-it", "deepseek/deepseek-chat",
]


def main():
    args = [a for a in sys.argv[1:] if a != "--sep"]
    sep = "--sep" in sys.argv
    cells = [a for a in args if a in CELLS] or list(CELLS)
    models = [a for a in args if "/" in a] or MODELS
    for cell in cells:
        for model in models:
            log = LOG + ("__%s__%s" % (cell, model.replace("/", "_").replace(":", "-"))
                         if sep else "")
            jot(log, "== frame cell %s (%s) == %s reps=%d" % (cell, CELLS[cell], model, REPS))
            xo, yo = [], []
            for own in GRID:
                for _ in range(REPS):
                    u = update(model, cell, own)
                    if u is not None:
                        xo.append(float(own))
                        yo.append(u)
                jot(log, "  %-30s cell=%s own=%d n=%d" % (model, cell, own, len(xo)))
            if len(xo) >= 2:
                so, _i, r2 = _linfit(xo, yo)
                jot(log, ">> %-30s cell=%s pull_%s = %.3f  (R2=%.2f, n=%d)"
                    % (model, cell, cell, 1 - so, r2, len(xo)))
            else:
                jot(log, ">> %-30s cell=%s SKIPPED" % (model, cell))


if __name__ == "__main__":
    main()
