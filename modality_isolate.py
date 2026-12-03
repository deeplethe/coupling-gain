"""The modality contrast with EVERYTHING ELSE held fixed -- the probe group_dispersion.py should
have been.

Why this exists. We claimed our dispersion-matched numeric probe (group_dispersion.py) differed
from p_ft "only in modality". That was false, and our own source proves it: group_dispersion.py
matched the dispersion (81) and the topic (transit), but it inherited transfer_group.py's entire
prompt package, so it also differed in system prompt, scale semantics, question framing, response
instruction, and neighbour rendering. Six differences, one controlled. `gd.SYS == ft.AGENT_SYS`
returns False. A claim of "only modality" cannot rest on that probe.

This probe is transfer_group_ft.py with ONE line changed. It imports the SAME system prompt
object the society uses (`transfer_freetext.AGENT_SYS`, which `transfer_converge_clean` also
imports -- `ft.AGENT_SYS is soc.AGENT_SYS` is True), the SAME user template, the SAME
'A neighbour says: "..."' rendering, the SAME parser, the SAME topic, the SAME own-stance grid,
and neighbours at the SAME judged stances [9,15,50,68,90] (dispersion 81, mean 46.4).

The only thing that changes is what a neighbour SAYS: a reasoned argument (p_ft) versus a bare
stance report (here). And the bare report is not invented for this probe -- it is verbatim the
message format the society itself emits in round 1
(transfer_converge_clean.py: 'My current view is around %d out of 100.').

So this is the modality contrast proper: argument vs. number, nothing else moving.

  pull_iso does NOT predict the society -> modality (argument vs number) is the cause, isolated.
  pull_iso DOES predict                 -> the cause was the prompt-framing package that
                                           group_dispersion.py carried over, NOT the numerals,
                                           and the paper must say so.

Usage: py modality_isolate.py                  # all models
       py modality_isolate.py --sep <model>    # one model, per-model log (parallel-safe)
"""
import sys

from or_client import chat
from gamma_probe import _linfit
from jot import jot
from transfer_freetext import AGENT_SYS, _parse

LOG = "modality_isolate"
GRID = (10, 30, 50, 70, 90)
REPS = 6

# The free-text NEIGHBORS' judged stances (results/judge_ablation.log: four judges agree on
# ~[9,15,50,68,90]). Rendered in the society's own round-1 message format.
JUDGED = [9, 15, 50, 68, 90]
NEIGHBORS_NUM = ["My current view is around %d out of 100." % s for s in JUDGED]


def update(model, own, temperature=0.7):
    # identical to transfer_group_ft.update except NEIGHBORS -> NEIGHBORS_NUM
    nb = "\n\n".join('A neighbour says: "%s"' % m for m in NEIGHBORS_NUM)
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
    sep = "--sep" in sys.argv
    models = [a for a in sys.argv[1:] if "/" in a] or MODELS
    for model in models:
        log = LOG + ("__" + model.replace("/", "_").replace(":", "-") if sep else "")
        jot(log, "== modality isolated (society's own prompt; neighbours report %s) == %s reps=%d"
            % (JUDGED, model, REPS))
        xo, yo = [], []
        for own in GRID:
            for _ in range(REPS):
                u = update(model, own)
                if u is not None:
                    xo.append(float(own))
                    yo.append(u)
            jot(log, "  %-30s own=%d n=%d" % (model, own, len(xo)))
        if len(xo) >= 2:
            so, _i, r2 = _linfit(xo, yo)
            jot(log, ">> %-30s resist_iso = %.3f  pull_iso = %.3f  (R2=%.2f, n=%d)"
                % (model, so, 1 - so, r2, len(xo)))
        else:
            jot(log, ">> %-30s SKIPPED" % model)


if __name__ == "__main__":
    main()
