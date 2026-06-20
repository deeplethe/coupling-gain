"""Robustness pass (addresses the recurring 'small N / K=3' reviewer concern):
larger societies (N=16) + more reps (K=5) on P1 (regime) and induced-polarization,
for DeepSeek + Claude. Detached on remote. Logs append (headers carry N=16, K=5).
"""
import subprocess
import sys

JOBS = [
    ["p1_reps.py", "deepseek/deepseek-v4-pro", "5", "16", "4"],
    ["p1_reps.py", "anthropic/claude-opus-4.8", "5", "16", "4"],
    ["induced_reps.py", "deepseek/deepseek-v4-pro", "5", "16", "5"],
    ["induced_reps.py", "anthropic/claude-opus-4.8", "5", "16", "5"],
]
for j in JOBS:
    print("=== RUN " + " ".join(j), flush=True)
    subprocess.run([sys.executable] + j, check=False)
print("ALL_DONE", flush=True)
