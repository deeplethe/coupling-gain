"""Driver: interior-prior demonstration on DeepSeek + Claude + GPT (detached on remote)."""
import subprocess
import sys

for j in [["interior_demo.py", "deepseek/deepseek-v4-pro", "5", "6", "4"],
          ["interior_demo.py", "anthropic/claude-opus-4.8", "5", "6", "4"],
          ["interior_demo.py", "openai/gpt-5.5", "5", "6", "4"]]:
    print("=== RUN " + " ".join(j), flush=True)
    subprocess.run([sys.executable] + j, check=False)
print("ALL_DONE", flush=True)
