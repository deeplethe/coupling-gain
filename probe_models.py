"""Which candidate models are actually alive and parseable? Run this before spending a panel's
worth of calls on model ids that 404 or never emit a STANCE line.

Our panel is 29 models and only 7 of them converge, so the pre-registered holdout carries 2
events and its correlation swings from -0.65 to -0.36 on dropping a single model. That is a
population problem, not a reps problem: the only fix is more models, and enough of them that the
converging tail is not 2 deep. This script is step 0 of that expansion.

A model passes if one cheap call returns a parseable STANCE. Anything else -- 404, timeout, an
unparseable reply -- is recorded with its reason and excluded before it can silently become an
n=4 fit in a downstream regression (which is exactly what qwen-2.5-7b became).

Usage: py probe_models.py    -> results/probe_models.log
"""
from or_client import chat
from transfer_freetext import AGENT_SYS, _parse
from jot import jot

LOG = "probe_models"

CANDIDATES = [
    "anthropic/claude-sonnet-4.5", "anthropic/claude-3.5-sonnet", "anthropic/claude-3-haiku",
    "openai/gpt-4o", "openai/gpt-4o-mini", "openai/o3-mini", "openai/gpt-5",
    "google/gemini-2.0-flash-001", "google/gemini-pro-1.5", "google/gemma-3-12b-it",
    "google/gemma-3-4b-it",
    "meta-llama/llama-3.2-3b-instruct", "meta-llama/llama-3.2-11b-vision-instruct",
    "meta-llama/llama-3.1-405b-instruct",
    "mistralai/mistral-7b-instruct", "mistralai/codestral-2501", "mistralai/pixtral-12b",
    "mistralai/mistral-nemo",
    "qwen/qwen-2.5-32b-instruct", "qwen/qwen3-30b-a3b", "qwen/qwen3-14b",
    "deepseek/deepseek-r1", "deepseek/deepseek-r1-distill-llama-70b",
    "x-ai/grok-3", "x-ai/grok-2-1212",
    "microsoft/phi-3.5-mini-128k-instruct", "microsoft/wizardlm-2-8x22b",
    "cohere/command-r-plus", "cohere/command-r",
    "nvidia/llama-3.1-nemotron-70b-instruct",
    "amazon/nova-pro-v1", "amazon/nova-lite-v1",
    "ai21/jamba-1-5-large",
    "perplexity/sonar",
    "nousresearch/hermes-3-llama-3.1-70b",
]

USER = ('The question: how much of the city budget should go to public transit (0-100)?\n'
        'Your current opinion: 50.\n\n'
        'A neighbour says: "My current view is around 20 out of 100."\n\n'
        'Reply with 1-2 sentences reacting in your own words, then end with exactly one line:\n'
        'STANCE: <number 0-100>')


def main():
    jot(LOG, "== model liveness probe == %d candidates" % len(CANDIDATES))
    alive, dead = [], []
    for m in CANDIDATES:
        try:
            t = chat([{"role": "system", "content": AGENT_SYS},
                      {"role": "user", "content": USER}], model=m, temperature=0.7)
        except Exception as e:  # noqa: BLE001
            jot(LOG, "  %-46s DEAD  (%s)" % (m, str(e)[:60].replace("\n", " ")))
            dead.append(m)
            continue
        s = _parse(t)
        if s is None:
            jot(LOG, "  %-46s UNPARSEABLE (no STANCE line): %r" % (m, (t or "")[:60]))
            dead.append(m)
        else:
            jot(LOG, "  %-46s ok    stance=%s" % (m, s))
            alive.append(m)
    jot(LOG, ">> alive %d / %d" % (len(alive), len(CANDIDATES)))
    jot(LOG, ">> ALIVE: %s" % " ".join(alive))
    jot(LOG, ">> DEAD:  %s" % " ".join(dead))


if __name__ == "__main__":
    main()
