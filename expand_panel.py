"""Extend the panel of models on which BOTH couplings are measured, so the pairwise-vs-group
relation is estimated on a broader and more diverse set of models rather than on the frontier
five alone. Both quantities are cheap single-round probes -- NO society simulation is run.

(Outcome, for the record: extending the panel from 15 to 28 models ATTENUATED the pairwise/group
anti-correlation, from Spearman rho=-0.48 to -0.29, and it does not reach significance. The
paper reports this rather than the frontier-only figure.)

For each model it measures, using the SAME code paths as the existing runs so the numbers are
directly comparable:
  * pairwise gamma   -> results/open_gamma3.log   (via gamma_probe.measure_gamma; per-rep + R2)
  * free-text p_ft   -> results/transfer_group_ft.log  (via transfer_group_ft.update)
Both logs are already read by correlate_gp.py once open_gamma3.log is added to its file list
(this repo's copy of correlate_gp.py has been updated to include it), so after a run just:
    py correlate_gp.py        # -> expanded n, new Spearman rho + permutation p (+ leave-one-out)

Usage
-----
    py expand_panel.py                       # run every model in MODELS below
    py expand_panel.py <model-id> [<id> ...] # run only these (parallel/durable: one per process)

Durability: or_client.chat has a per-call hard timeout and jot() flushes every line, so a killed
run keeps all results computed so far. For reliability run models in small batches or one-per-
process (see the note in PROGRESS.md about long background jobs). Requires OPENROUTER_API_KEY in
.env. Each model costs ~ (5x20x3) gamma calls + (5x6) p_ft calls ~= 330 short completions.
"""
import sys

from gamma_probe import measure_gamma
from gamma_probe import _linfit
from transfer_group_ft import update as pft_update, GRID as PFT_GRID
from jot import jot

# --- tunables (match the existing closed/open runs) ---
GAMMA_REPS = 20   # outer reps for pairwise gamma (open_gamma.py uses 20)
GAMMA_INNER = 3   # inner reps per neighbour value inside measure_gamma
PFT_REPS = 6      # reps per own-stance grid point for p_ft (transfer_group_ft.py uses 6)
GAMMA_LOG = "open_gamma3"
PFT_LOG = "transfer_group_ft"   # append to the SAME file correlate_gp.py already reads

# --- CANDIDATE MODELS -------------------------------------------------------
# VERIFY every id against https://openrouter.ai/models before running (availability + exact slug
# drift, and each run costs money). Edit freely. Goal: ~8-12 NEW models (not already in the
# closed-5 or open-11 set) spanning the coupling range, to roughly double the gamma<->p_ft panel.
MODELS = [
    # verified present in the live OpenRouter catalog (2026-07), none overlapping the existing
    # closed-5 / open-11 panel; diverse across providers and sizes, biased toward cheaper tiers.
    "anthropic/claude-haiku-4.5",
    "openai/gpt-5-mini",
    "openai/gpt-4.1",
    "google/gemini-2.5-flash",
    "google/gemma-3-27b-it",
    "deepseek/deepseek-chat-v3.1",
    "qwen/qwen3-32b",
    "qwen/qwen3-235b-a22b",
    "mistralai/mistral-medium-3",
    "mistralai/ministral-8b-2512",
    "cohere/command-a",
    "meta-llama/llama-4-scout",
    "microsoft/phi-4",
    "x-ai/grok-4.5",
]


def _mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = (sum((x - m) ** 2 for x in xs) / n) ** 0.5 if n > 1 else 0.0
    return m, sd


def measure_gamma_reps(model, glog, reps=GAMMA_REPS, inner=GAMMA_INNER):
    """Pairwise gamma, per-rep logged with R2 so a bootstrap CI / R2-filter can be applied offline."""
    jot(glog, "== panel gamma == %s reps=%d inner=%d" % (model, reps, inner))
    gs = []
    for r in range(reps):
        res = measure_gamma(model, reps=inner, verbose=False)
        g = res["gamma"]
        if g == g:  # not nan
            gs.append(g)
            jot(glog, "  %-40s rep%d: gamma=%.3f (R2=%.2f)" % (model, r + 1, g, res["r2"]))
    if gs:
        m, sd = _mean_std(gs)
        jot(glog, ">> %-40s gamma = %.3f +/- %.3f  (n=%d)" % (model, m, sd, len(gs)))
    else:
        jot(glog, ">> %-40s SKIPPED (no valid gamma fit)" % model)


def measure_pft(model, plog, reps=PFT_REPS):
    """Free-text group pull p_ft = 1 - resistance slope; SAME probe as transfer_group_ft.py."""
    jot(plog, "== panel freetext group (pull-to-centre) == %s reps=%d" % (model, reps))
    xo, yo = [], []
    for own in PFT_GRID:
        for _ in range(reps):
            u = pft_update(model, own)
            if u is not None:
                xo.append(float(own))
                yo.append(u)
        jot(plog, "  %-26s own=%d n=%d" % (model, own, len(yo)))
    if len(xo) >= 2:
        so, _, r2 = _linfit(xo, yo)
        jot(plog, ">> %-26s resist_ft = %.3f  pull_ft = %.3f  (R2=%.2f, n=%d)" %
            (model, so, 1 - so, r2, len(xo)))
    else:
        jot(plog, ">> %-26s SKIPPED (insufficient parseable responses)" % model)


def run_model(model, sep=False):
    # sep=True -> per-model log files (safe for PARALLEL workers; merge afterwards). Default
    # writes to the shared open_gamma3.log / transfer_group_ft.log (sequential, single process).
    if sep:
        tag = "__" + model.replace("/", "_").replace(":", "-")
        glog, plog = GAMMA_LOG + tag, PFT_LOG + tag
    else:
        glog, plog = GAMMA_LOG, PFT_LOG
    print("\n=== %s (sep=%s) ===" % (model, sep), flush=True)
    measure_gamma_reps(model, glog)   # -> <glog>.log
    measure_pft(model, plog)          # -> <plog>.log


def main():
    sep = "--sep" in sys.argv
    models = [a for a in sys.argv[1:] if "/" in a] or MODELS
    print("expanding panel over %d model(s); sep=%s" % (len(models), sep), flush=True)
    for model in models:
        run_model(model, sep=sep)
    # under --sep, a launcher merges results/open_gamma3__*.log and transfer_group_ft__*.log into
    # the canonical logs, then runs correlate_gp.py.
    print("\nDONE.", flush=True)


if __name__ == "__main__":
    main()
