"""Pilot: measure the social coupling gain (gamma) for one model via OpenRouter.

Usage:   python run_pilot.py [model_id]
Example: python run_pilot.py openai/gpt-5.5
"""
import sys

from gamma_probe import measure_gamma


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "openai/gpt-5.5"
    print("== Social coupling gain (gamma) pilot ==")
    print("model:", model)
    print("gamma = how much an agent's updated opinion follows its neighbor "
          "(0=ignores, 1=fully adopts)\n")
    res = measure_gamma(model)
    print("\n--- RESULT ---")
    print("gamma (coupling gain) = %.3f" % res["gamma"])
    print("intercept             = %.1f" % res["intercept"])
    print("linear-fit R^2        = %.3f" % res["r2"])
    print("samples               = %d" % res["n"])
    g = res["gamma"]
    if g < 0.33:
        tag = "STUBBORN -> society tends to PRESERVE diversity"
    elif g < 0.66:
        tag = "MODERATE -> regime depends on network density (gamma * lambda_max)"
    else:
        tag = "SYCOPHANTIC -> society tends to COLLAPSE to consensus"
    print("\ninterpretation: gamma=%.2f -> %s" % (g, tag))


if __name__ == "__main__":
    main()
