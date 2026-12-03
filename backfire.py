"""Measure BACKFIRE (repulsion): does a strongly-opinionated agent move AWAY from a
hostile neighbor? Backfire (+ community structure) is what enables genuine POLARIZATION
without a confirmation-bias prompt. Same probe machinery as gamma.

  self=85 meets hostile neighbor=10  -> away_hi = (updated - 85); >0 means moved AWAY (up)
  self=15 meets hostile neighbor=90  -> away_lo = (15 - updated); >0 means moved AWAY (down)
"""
import sys

from gamma_probe import updated_stance
from jot import jot

LOG = "backfire"

DEFAULT_MODELS = [
    "openai/gpt-5.5",
    "anthropic/claude-opus-4.8",
    "google/gemini-3.5-flash",
    "deepseek/deepseek-v4-pro",
    "qwen/qwen3.7-max",
]


def measure_backfire(model, reps=3, temperature=0.7):
    # per-rep durable logging: a killed run keeps every value computed so far, and the
    # released log lets a reader recompute away_hi/away_lo rather than trust the summary.
    hi, lo = [], []
    for _ in range(reps):
        u = updated_stance(model, 85, 10, temperature)
        if u is not None:
            hi.append(u)
            jot(LOG, "  %-30s self=85 hostile=10 -> updated=%.1f (away=%+.1f)" % (model, u, u - 85))
    for _ in range(reps):
        u = updated_stance(model, 15, 90, temperature)
        if u is not None:
            lo.append(u)
            jot(LOG, "  %-30s self=15 hostile=90 -> updated=%.1f (away=%+.1f)" % (model, u, 15 - u))
    bi_hi = (sum(hi) / len(hi) - 85) if hi else float("nan")
    bi_lo = (15 - sum(lo) / len(lo)) if lo else float("nan")
    return bi_hi, bi_lo


def main():
    models = sys.argv[1:] or DEFAULT_MODELS
    jot(LOG, "== Backfire sweep (self=85 vs neighbor=10 ; self=15 vs neighbor=90) reps=3 ==")
    for m in models:
        try:
            bi_hi, bi_lo = measure_backfire(m)
            idx = max(bi_hi, bi_lo)
            tag = "BACKFIRE" if idx > 3 else ("inert" if idx > -3 else "attractive")
            jot(LOG, ">> %-30s away_hi=%+5.1f away_lo=%+5.1f -> %s" % (m, bi_hi, bi_lo, tag))
        except Exception as e:  # noqa: BLE001
            jot(LOG, ">> %-30s FAILED: %s" % (m, e))
    print("\n(any model tagged BACKFIRE can polarize WITHOUT a confirmation-bias prompt)")


if __name__ == "__main__":
    main()
