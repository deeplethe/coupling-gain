"""Error bars on gamma: repeat the gamma measurement R times per model -> mean +/- std.
Durable (jot per line) + hard-timeout-protected (via or_client.chat). One job, loops models.

Usage: python gamma_reps.py [reps] [inner]
"""
import sys

from gamma_probe import measure_gamma
from jot import jot

LOG = "gamma_reps"
MODELS = [
    "deepseek/deepseek-v4-pro",
    "openai/gpt-5.5",
    "anthropic/claude-opus-4.8",
    "google/gemini-3.5-flash",
    "qwen/qwen3.7-max",
]


def mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = (sum((x - m) ** 2 for x in xs) / n) ** 0.5 if n > 1 else 0.0
    return m, sd


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    inner = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    jot(LOG, "== gamma error bars ==  reps=%d inner=%d" % (reps, inner))
    for model in MODELS:
        gs = []
        for r in range(reps):
            res = measure_gamma(model, reps=inner, verbose=False)
            gs.append(res["gamma"])
            jot(LOG, "  %-26s rep%d: gamma=%.3f (R2=%.2f)" % (model, r + 1, res["gamma"], res["r2"]))
        m, sd = mean_std(gs)
        jot(LOG, ">> %-26s gamma = %.3f +/- %.3f  (n=%d)" % (model, m, sd, len(gs)))
    jot(LOG, "== done ==")


if __name__ == "__main__":
    main()
