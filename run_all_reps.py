"""Driver: run the full robustness sweep (全补) sequentially. Python subprocess (no shell
quoting / CRLF issues). Launched detached (nohup) on the remote; jot writes results/*.log.
"""
import subprocess
import sys

JOBS = [
    ["authenticity_reps.py", "deepseek/deepseek-v4-pro", "3", "4", "3"],
    ["authenticity_reps.py", "anthropic/claude-opus-4.8", "3", "4", "3"],
    ["p1_reps.py", "deepseek/deepseek-v4-pro", "3", "6", "4"],
    ["p1_reps.py", "anthropic/claude-opus-4.8", "3", "6", "4"],
    ["induced_reps.py", "deepseek/deepseek-v4-pro", "3", "6", "5"],
    ["induced_reps.py", "anthropic/claude-opus-4.8", "3", "6", "5"],
]

for j in JOBS:
    print("=== RUN " + " ".join(j), flush=True)
    subprocess.run([sys.executable] + j, check=False)
print("ALL_DONE", flush=True)
