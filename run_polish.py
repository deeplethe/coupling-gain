"""Polish batch (push toward 4.5), detached on remote:
 (1) regenerate full 5-model gamma_reps (fixes truncated Qwen);
 (2) flat-earth bias CI at K=10 for all 5 models;
 (3) interior measurement WITH per-cell slope CIs + explicit thresholds, all 5 models.
"""
import subprocess
import sys

MODELS = ["deepseek/deepseek-v4-pro", "anthropic/claude-opus-4.8", "openai/gpt-5.5",
          "google/gemini-3.5-flash", "qwen/qwen3.7-max"]

JOBS = [["gamma_reps.py", "3", "3"]]
JOBS += [["flatearth_ci.py", m, "10"] for m in MODELS]
JOBS += [["interior_measure_ci.py", m, "3", "6", "3"] for m in MODELS]

for j in JOBS:
    print("=== RUN " + " ".join(j), flush=True)
    subprocess.run([sys.executable] + j, check=False)
print("ALL_DONE", flush=True)
