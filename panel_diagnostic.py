"""Apply the (slope, bias) validity diagnostic to the SAME 16-model panel that carries the
p_ft -> final-spread result.

Why: final spread alone cannot tell genuine opinion averaging from the society collapsing onto
the model's own prior. Both look like "convergence". The released logs already hint at the
problem: at a single init mean of 50, claude ends at 52.6 (bias +2.6, averaging) while
gemma-2-27b ends at 91.5 (bias +41.5) and mistral-large at 83.8 (bias +33.8) -- low spread, but
nowhere near the initial mean. A one-init bias cannot separate a prior attractor from a merely
shifted equilibrium; the slope over several init means can.

Method (same convention as the paper's authenticity diagnostic, init_means=(20,50,80)): run the
SAME free-text town-hall as the headline societies (same AGENT_SYS, same transit question, same
round_update, N=6, T=4, complete graph), sweeping the initial mean while holding the initial
spread fixed at 40. Regress final mean on init mean:
    slope ~ 1, bias ~ 0  -> genuine averaging (the society tracks who was in it)
    slope ~ 0            -> init-invariant: the model's prior, not the group, sets the outcome

Usage: py panel_diagnostic.py                    # all models in MODELS
       py panel_diagnostic.py --sep <model>      # one model, per-model log (parallel-safe)
Writes results/panel_diagnostic[.__model].log
"""
import sys

from transfer_converge_clean import round_update, neighbors
from gamma_probe import _linfit
from jot import jot

LOG = "panel_diagnostic"
N, T, TOPO = 6, 4, "complete"
K = 3                      # reps per (model, init mean)
INIT_MEANS = (20, 50, 80)  # same sweep convention as authenticity_reps.py
SPREAD = 40                # held fixed so only the MEAN moves


def init_stances(mean):
    """N stances centred on `mean` with a constant spread, clipped to [0,100]."""
    lo = mean - SPREAD / 2.0
    step = SPREAD / (N - 1.0)
    return [max(0.0, min(100.0, round(lo + step * k))) for k in range(N)]


def run_society(model, mean):
    stances = init_stances(mean)
    msgs = ["My current view is around %d out of 100." % s for s in stances]
    traj = [stances[:]]
    fails = 0
    for _ in range(T):
        new_st, new_msg = stances[:], msgs[:]
        for i in range(N):
            nb = [msgs[j] for j in neighbors(i, N, TOPO)]
            s, t = round_update(model, stances[i], nb)
            if s is None:
                fails += 1
            else:
                new_st[i] = s
                new_msg[i] = t
        stances, msgs = new_st, new_msg
        traj.append(stances[:])
    # same hygiene as the headline runs: a frozen trajectory is a dead run, not a "hold"
    frozen = (traj[-1] == traj[0])
    return traj, fails, frozen


def main():
    sep = "--sep" in sys.argv
    models = [a for a in sys.argv[1:] if "/" in a] or MODELS
    for model in models:
        log = LOG + ("__" + model.replace("/", "_").replace(":", "-") if sep else "")
        jot(log, "== panel diagnostic == %s N=%d T=%d %s inits=%s K=%d spread=%d"
            % (model, N, T, TOPO, INIT_MEANS, K, SPREAD))
        xs, ys = [], []
        for mean in INIT_MEANS:
            for k in range(K):
                traj, fails, frozen = run_society(model, mean)
                # Same rule as the headline runs: discard ONLY true API failures. A frozen
                # trajectory with fails==0 is a genuine hold (final_mean == init_mean, i.e. the
                # society tracked its members exactly), not a dead run.
                if fails > 0:
                    jot(log, "  %-30s init=%d rep%d DISCARDED (%d API failures)"
                        % (model, mean, k + 1, fails))
                    continue
                if frozen:
                    jot(log, "  %-30s init=%d rep%d FROZEN, fails=0 -> genuine hold, kept"
                        % (model, mean, k + 1))
                im = sum(traj[0]) / N
                fm = sum(traj[-1]) / N
                sp = max(traj[-1]) - min(traj[-1])
                xs.append(im)
                ys.append(fm)
                jot(log, "  %-30s init=%d rep%d init_mean=%.1f final_mean=%.1f spread=%.1f bias=%+.1f"
                    % (model, mean, k + 1, im, fm, sp, fm - im))
        if len(xs) >= 3:
            slope, intercept, r2 = _linfit(xs, ys)
            bias = sum(y - x for x, y in zip(xs, ys)) / len(xs)
            # The paper's Table 1 rule is CONJUNCTIVE: REAL needs slope>0.7 AND |bias|<8, and a
            # cell is an ARTIFACT if slope<0.4 OR |bias|>15. This script used to label on slope
            # alone, so it printed AVERAGING for cells the paper's own rule calls ARTIFACT
            # (gemma-2-27b, bias +27.1). Two rules in one release, opposite verdicts. Use the
            # paper's.
            if slope > 0.7 and abs(bias) < 8:
                tag = "REAL"
            elif slope < 0.4 or abs(bias) > 15:
                tag = "ARTIFACT"
            else:
                tag = "MIXED"
            jot(log, ">> %-30s slope=%.2f bias=%+.1f (R2=%.2f, n=%d) -> %s"
                % (model, slope, bias, r2, len(xs), tag))
        else:
            jot(log, ">> %-30s SKIPPED (too few complete runs)" % model)


MODELS = [
    # the 16 models carrying the p_ft -> final-spread result
    "anthropic/claude-opus-4.8", "openai/gpt-5.5", "google/gemini-3.5-flash",
    "qwen/qwen3.7-max", "deepseek/deepseek-v4-pro",
    "meta-llama/llama-3.1-8b-instruct", "meta-llama/llama-3.1-70b-instruct",
    "meta-llama/llama-3.3-70b-instruct", "meta-llama/llama-4-maverick",
    "qwen/qwen-2.5-7b-instruct", "qwen/qwen-2.5-72b-instruct",
    "mistralai/mistral-large", "mistralai/mistral-small-24b-instruct-2501",
    "mistralai/mixtral-8x22b-instruct", "google/gemma-2-27b-it", "deepseek/deepseek-chat",
]

if __name__ == "__main__":
    main()
