# Scale-free check: prediction fixed before any run

Written 2026-10-25T00:07:48+08:00, before the first scale-free society call.

Design: Barabasi-Albert N=20, m=2 (seed 0; degrees 12,11,6,5,4,3x6,2x9), T=4, K=5 reps, same town-hall prompt and hygiene as the headline societies (`scalefree_society.py`). p_ft = registered values, not refit.

| model | registered p_ft | R2 |
|---|---|---|
| qwen/qwen-2.5-7b-instruct | +0.512 | 0.71 |
| mistralai/mistral-large | +0.463 | 0.84 |
| anthropic/claude-haiku-4.5 | +0.333 | 0.96 |
| meta-llama/llama-3.2-3b-instruct | +0.288 | 0.83 |
| google/gemma-2-27b-it | +0.137 | 0.99 |
| mistralai/mistral-small-24b-instruct-2501 | +0.105 | 0.94 |
| qwen/qwen3-14b | +0.092 | 0.98 |
| google/gemma-3-27b-it | +0.033 | 0.94 |
| openai/gpt-4o-mini | +0.000 | 1.00 |
| meta-llama/llama-3.1-70b-instruct | -0.102 | 0.95 |

Predictions:
1. Spearman rho(p_ft, mean final spread) < 0 over the 10 models, one-sided permutation p < 0.05.
2. Group separation as in the paper's topology checks: mean final spread of the five highest-p_ft models is below that of the five lowest.
3. Absolute convergence is NOT predicted: on a sparse graph with T=4 fewer models may converge than on the complete graph.

All runs are reported whatever they show; models with failed runs are listed, not dropped silently.

---

# Outcome (scored by `scalefree_score.py`, output in `scalefree_score.out`)

All 10 preregistered models, OpenRouter, K=5 each:

1. Spearman rho(p_ft, mean final spread) = -0.879, one-sided permutation p = 0.0008. **Held.**
2. Five highest-p_ft models: mean spread 34.9; five lowest: 74.6. Every high-group spread (max 44.0) is below every low-group spread (min 66.6). **Held.**
3. No model converged (lowest mean spread 25.2, claude-haiku-4.5). As predicted.

Deviations, reported rather than hidden:
- A one-rep pilot (mistral-small, target=1) ran first; scoring uses only the target=5 batches.
- mistralai/mistral-large: the first batch at 20 concurrent calls lost all 15 attempts to API failures (likely rate limiting: single calls succeeded). It was rerun with 4 concurrent calls (WORKERS=4), same protocol, and gave 5/5 clean runs.
- Four models were also run on SiliconFlow before OpenRouter credit was available (two of them not preregistered). They are a different provider from the p_ft measurement and are scored separately: n=4, rho=-0.316, uninformative because three of the four share p_ft 0.092-0.096.
