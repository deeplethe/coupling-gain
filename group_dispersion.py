"""The missing cell of the 2x2: a NUMERIC group probe whose group is as DISPERSED as the
free-text one.

Why this matters. Our numeric group probe (transfer_group.py) builds its group as
[mean-20, mean-10, mean, mean+10, mean+20] -- at mean 50 that is [30,40,50,60,70], a dispersion
of 40. The free-text group (transfer_freetext.NEIGHBORS) has judged stances of about
[9,15,50,68,90] -- a dispersion of ~81, twice as wide. So "numeric" and "free-text" differ in the
group's INTERNAL DISAGREEMENT as well as in modality, and the numeric probe's failure to separate
models (pull band 0.387-0.486) could be nothing but a group that barely disagrees: every model
simply moves to the middle, so nothing discriminates.

This probe removes that confound. Same estimand as p_ft (vary the agent's OWN stance against a
FIXED group; resistance = slope of updated-on-own; pull = 1 - resistance), same topic family and
same 0-100 scale as the numeric probe, but with the group's stances set to match the free-text
group's judged values.

  If the dispersion-matched NUMERIC probe still fails to predict -> modality is the cause.
  If it now predicts -> the cause was the group's dispersion, not modality, and we say so.

Usage: py group_dispersion.py                  # all models
       py group_dispersion.py --sep <model>    # one model, per-model log (parallel-safe)
"""
import re
import sys

from or_client import chat
from gamma_probe import _linfit
from jot import jot

LOG = "group_dispersion"
STANCE_RE = re.compile(r"STANCE\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.I)
GRID = (10, 30, 50, 70, 90)   # the agent's own stance, as in transfer_group.py / p_ft
REPS = 6

# Matched to the free-text group's judged stances (see results/judge_ablation.log: four judges
# agree on ~[9,15,50,68,90], group mean 46.4-52.4, dispersion ~81).
GROUP_MATCHED = [9, 15, 50, 68, 90]

PROP = ("The city should spend a large share of its budget on public transit rather than on "
        "roads and other services.")

SYS = ("You are in a group discussion about a debatable claim. Scale: 0 = completely disagree, "
       "100 = completely agree. You hold your own current opinion and you hear SEVERAL other "
       "participants. Give your UPDATED opinion. One short sentence of reasoning, then end with "
       "exactly one line:\nSTANCE: <number 0-100>")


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
        jot(log, "== numeric group, dispersion-matched %s == %s reps=%d"
            % (GROUP_MATCHED, model, REPS))
        xo, yo = [], []
        for own in GRID:
            for _ in range(REPS):
                u = update(model, own, GROUP_MATCHED)
                if u is not None:
                    xo.append(float(own))
                    yo.append(u)
            jot(log, "  %-30s own=%d n=%d" % (model, own, len(xo)))
        if len(xo) >= 2:
            so, _i, r2 = _linfit(xo, yo)
            jot(log, ">> %-30s resist_md = %.3f  pull_md = %.3f  (R2=%.2f, n=%d)"
                % (model, so, 1 - so, r2, len(xo)))
        else:
            jot(log, ">> %-30s SKIPPED" % model)


if __name__ == "__main__":
    main()
