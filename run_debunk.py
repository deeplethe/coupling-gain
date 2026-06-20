"""Driver: issue-sweep debunk demonstration on DeepSeek + Claude (detached on remote)."""
import subprocess
import sys

JOBS = [
    ["issues_sweep.py", "deepseek/deepseek-v4-pro", "2", "4", "3"],
    ["issues_sweep.py", "anthropic/claude-opus-4.8", "2", "4", "3"],
]
for j in JOBS:
    print("=== RUN " + " ".join(j), flush=True)
    subprocess.run([sys.executable] + j, check=False)
print("ALL_DONE", flush=True)
