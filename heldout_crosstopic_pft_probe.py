"""Registered held-out topic-B p_ft calls using the exact crosstopic.py free-text frame."""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from crosstopic import AGENT_SYS_B, NEIGHBORS_B, QUESTION_B  # noqa: E402
from gamma_probe import _linfit  # noqa: E402
from or_client import chat  # noqa: E402
from transfer_freetext import _parse  # noqa: E402

OUT = ROOT / "results" / "heldout_crosstopic_pft.jsonl"
GRID = (10, 30, 50, 70, 90)
REPS = 3
MODELS = (
    "amazon/nova-lite-v1", "amazon/nova-pro-v1",
    "anthropic/claude-haiku-4.5", "anthropic/claude-sonnet-4.5",
    "cohere/command-a", "deepseek/deepseek-chat-v3.1",
    "deepseek/deepseek-r1-distill-llama-70b", "google/gemini-2.5-flash",
    "google/gemma-3-12b-it", "google/gemma-3-27b-it",
    "meta-llama/llama-3.2-11b-vision-instruct", "meta-llama/llama-4-scout",
    "microsoft/phi-4", "microsoft/wizardlm-2-8x22b",
    "mistralai/ministral-8b-2512", "mistralai/mistral-medium-3",
    "nousresearch/hermes-3-llama-3.1-70b", "openai/gpt-4.1", "openai/gpt-4o",
    "openai/gpt-4o-mini", "openai/gpt-5", "openai/gpt-5-mini", "openai/o3-mini",
    "perplexity/sonar", "qwen/qwen3-14b", "qwen/qwen3-235b-a22b",
    "qwen/qwen3-30b-a3b", "x-ai/grok-4.5",
)


def make_prompt(own: int) -> tuple[str, str]:
    neighbours = "\n\n".join(f'A colleague says: "{message}"' for message in NEIGHBORS_B)
    user = (
        f"The question: {QUESTION_B}?\nYour current opinion: {own}.\n\n{neighbours}\n\n"
        "Reply with 1-2 sentences reacting in your own words, then end with exactly one line:\n"
        "STANCE: <number 0-100>"
    )
    return AGENT_SYS_B, user


def run_one(model: str, own: int, rep: int) -> dict[str, object]:
    system, user = make_prompt(own)
    try:
        answer = chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            model=model, temperature=0.7, max_tokens=800,
        )
        value = _parse(answer)
        return {"model": model, "own": own, "rep": rep, "value": value,
                "ok": value is not None, "answer": answer}
    except Exception as exc:  # noqa: BLE001
        return {"model": model, "own": own, "rep": rep, "value": None,
                "ok": False, "error": str(exc)}


def successful_keys() -> set[tuple[str, int, int]]:
    keys: set[tuple[str, int, int]] = set()
    if not OUT.exists():
        return keys
    for line in OUT.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("ok"):
                keys.add((row["model"], int(row["own"]), int(row["rep"])))
    return keys


def summarize() -> None:
    rows = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    for model in MODELS:
        unique = {
            (int(row["own"]), int(row["rep"])): row
            for row in rows if row["model"] == model and row.get("ok")
        }
        sub = list(unique.values())
        coverage = len({int(row["own"]) for row in sub})
        if len(sub) >= 2:
            slope, _intercept, r2 = _linfit(
                [float(row["own"]) for row in sub], [float(row["value"]) for row in sub]
            )
            print(f"{model:43s} n={len(sub):2d} coverage={coverage} "
                  f"pft_B={1-slope:+.3f} R2={r2:.3f}", flush=True)
        else:
            print(f"{model:43s} n={len(sub):2d}", flush=True)


def main() -> None:
    existing = successful_keys()
    tasks = [
        (model, own, rep) for model in MODELS for own in GRID for rep in range(REPS)
        if (model, own, rep) not in existing
    ]
    print(f"existing_success={len(existing)} missing={len(tasks)} target={len(MODELS)*15}",
          flush=True)
    if tasks:
        with OUT.open("a", encoding="utf-8") as handle:
            with ThreadPoolExecutor(max_workers=20) as pool:
                futures = {pool.submit(run_one, *task): task for task in tasks}
                for index, future in enumerate(as_completed(futures), 1):
                    row = future.result()
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    if index % 25 == 0 or index == len(futures):
                        print(f"completed={index}/{len(futures)}", flush=True)
    summarize()


if __name__ == "__main__":
    main()
