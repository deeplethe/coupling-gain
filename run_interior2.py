"""Driver: measurement-grade interior-prior test on all 5 models (detached on remote)."""
import subprocess
import sys

for m in ["deepseek/deepseek-v4-pro", "anthropic/claude-opus-4.8", "openai/gpt-5.5",
          "google/gemini-3.5-flash", "qwen/qwen3.7-max"]:
    j = ["interior_measure.py", m, "3", "6", "3"]
    print("=== RUN " + " ".join(j), flush=True)
    subprocess.run([sys.executable] + j, check=False)
print("ALL_DONE", flush=True)
