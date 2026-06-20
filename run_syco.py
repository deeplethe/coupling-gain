"""Driver: sycophancy/prompt-invariance control on DeepSeek + Claude (detached on remote)."""
import subprocess
import sys

for j in [["sycophancy_control.py", "deepseek/deepseek-v4-pro", "3"],
          ["sycophancy_control.py", "anthropic/claude-opus-4.8", "3"]]:
    print("=== RUN " + " ".join(j), flush=True)
    subprocess.run([sys.executable] + j, check=False)
print("ALL_DONE", flush=True)
