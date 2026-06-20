"""Minimal dependency-free OpenRouter chat client (Python stdlib only)."""
import os
import time
import json
import threading
import urllib.request

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def _load_env():
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(os.getcwd(), ".env"), os.path.join(here, ".env")):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith("#") or "=" not in s:
                        continue
                    k, v = s.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
            return


_load_env()


def _post(payload, headers, out):
    try:
        req = urllib.request.Request(
            OPENROUTER_URL, data=json.dumps(payload).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=90) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        out["val"] = obj["choices"][0]["message"]["content"]
    except Exception as e:  # noqa: BLE001
        out["err"] = e


def chat(messages, model, temperature=0.7, max_tokens=800, retries=3, hard_timeout=100):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY not set; put it in .env")
    payload = {"model": model, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    headers = {
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
        "HTTP-Referer": "https://local.research",
        "X-Title": "social-coupling-gain",
    }
    last = None
    for attempt in range(retries):
        out = {}
        t = threading.Thread(target=_post, args=(payload, headers, out), daemon=True)
        t.start()
        t.join(hard_timeout)  # HARD wall-clock cap: a stalled socket can't freeze the run
        if "val" in out:
            return out["val"]
        last = out.get("err") or TimeoutError("hard timeout %ss (call abandoned)" % hard_timeout)
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("OpenRouter call failed after %d tries: %s" % (retries, last))
