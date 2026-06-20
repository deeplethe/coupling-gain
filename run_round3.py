"""Round-2->3 experiment batch (detached on remote):
 (1) boundary-censoring control (DeepSeek, Claude) — the #1 reviewer blocker;
 (2) 5-model coverage: authenticity_reps + induced_reps for GPT-5.5, Gemini, Qwen.
"""
import subprocess
import sys

JOBS = [
    ["censoring_control.py", "deepseek/deepseek-v4-pro", "5", "6", "4"],
    ["censoring_control.py", "anthropic/claude-opus-4.8", "5", "6", "4"],
    ["authenticity_reps.py", "openai/gpt-5.5", "3", "4", "3"],
    ["authenticity_reps.py", "google/gemini-3.5-flash", "3", "4", "3"],
    ["authenticity_reps.py", "qwen/qwen3.7-max", "3", "4", "3"],
    ["induced_reps.py", "openai/gpt-5.5", "3", "6", "5"],
    ["induced_reps.py", "google/gemini-3.5-flash", "3", "6", "5"],
    ["induced_reps.py", "qwen/qwen3.7-max", "3", "6", "5"],
]
for j in JOBS:
    print("=== RUN " + " ".join(j), flush=True)
    subprocess.run([sys.executable] + j, check=False)
print("ALL_DONE", flush=True)
