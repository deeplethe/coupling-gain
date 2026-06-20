"""Driver: debunk battery with CIs (K=5, 6 issues) on 4 models — the accept-blocking fix."""
import subprocess
import sys

for m in ["deepseek/deepseek-v4-pro", "anthropic/claude-opus-4.8", "openai/gpt-5.5",
          "google/gemini-3.5-flash"]:
    j = ["issues_ci.py", m, "5", "4", "3"]
    print("=== RUN " + " ".join(j), flush=True)
    subprocess.run([sys.executable] + j, check=False)
print("ALL_DONE", flush=True)
