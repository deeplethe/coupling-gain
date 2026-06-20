"""Cross-model gamma sweep: measure the social coupling gain for several frontier LLMs.

Usage:   python cross_model.py [model_id ...]
Default: a current frontier set. Produces the "gamma varies by model" comparison
(Figure 1 candidate; also the rebuttal to the 'just prompting' objection).
"""
import sys

from gamma_probe import measure_gamma

DEFAULT_MODELS = [
    "openai/gpt-5.5",
    "anthropic/claude-opus-4.8",
    "google/gemini-3.5-flash",
    "deepseek/deepseek-v4-pro",
    "qwen/qwen3.7-max",
]


def main():
    models = sys.argv[1:] or DEFAULT_MODELS
    rows = []
    for m in models:
        print("\n=== %s ===" % m, flush=True)
        try:
            res = measure_gamma(m, reps=3)
            rows.append((m, res["gamma"], res["r2"], res["n"]))
        except Exception as e:  # noqa: BLE001
            print("  FAILED:", e, flush=True)
            rows.append((m, float("nan"), float("nan"), 0))

    print("\n\n==== CROSS-MODEL gamma SUMMARY ====")
    print("%-34s %8s %8s %5s" % ("model", "gamma", "R^2", "n"))
    for m, g, r2, n in rows:
        print("%-34s %8.3f %8.3f %5d" % (m, g, r2, n))
    print("\n(gamma high -> sycophantic/consensus-prone; gamma low -> stubborn/diversity-preserving)")


if __name__ == "__main__":
    main()
