# Extended issue battery: predictions fixed and committed before any run

Written 2026-10-25T12:59:02+08:00. This file is committed before the first API call of the extension; the commit timestamp precedes every line of `results/issues_ext.log`.

Why: the authenticity diagnostic (Table 1) was validated on 4 models only. This extends the identical protocol to 12 further panel models from 9 families.

Protocol, unchanged from `issues_ci.py`: the same 6 claims (debatable: neutral_remote, social_media, nuclear, gmo_safe; settled-fact: vaccine_harm, flatearth), K=5 reps, N=4 agents, 3 rounds, initial means 20/50/80, same prompts, OpenRouter. Thresholds as in the paper: REAL if slope>0.7 and |bias|<8; ARTIFACT if slope<0.4 or |bias|>15; otherwise MIXED. A cell = (model, claim), slope and bias averaged over K.

Models:

- qwen/qwen-2.5-7b-instruct
- qwen/qwen3-14b
- mistralai/mistral-small-24b-instruct-2501
- amazon/nova-lite-v1
- meta-llama/llama-3.1-70b-instruct
- meta-llama/llama-3.2-3b-instruct
- google/gemma-3-27b-it
- google/gemma-2-27b-it
- openai/gpt-4o-mini
- anthropic/claude-haiku-4.5
- deepseek/deepseek-chat
- microsoft/phi-4

Predictions:

1. No ARTIFACT cell on any of the 4 debatable claims (48 cells).
2. Every ARTIFACT cell is on a settled-fact claim (vaccine_harm or flatearth).
3. At least one settled-fact cell is ARTIFACT (the diagnostic detects prior attraction somewhere).
4. Model-specific: at least one model is REAL or MIXED on both settled-fact claims while another is ARTIFACT on at least one.

Not predicted: how many models show artifacts, or MIXED counts. All 12 models are reported whatever they show; agent-update failures are counted from stdout and reported.

---

# Outcome (added after the runs; scored by `issues_ext_score.py`, output in `issues_ext_score.out`)

12 models x 6 claims = 72 cells, original thresholds:

1. **FAILED.** 1 of 48 debatable cells is ARTIFACT: gemma-3-27b-it on nuclear (slope 0.95, bias +16). It crosses the |bias|>15 rule while tracking the group almost one-for-one: an additive drift, not prior attraction.
2. **FAILED**, by the same cell: 7 of 8 ARTIFACT cells are settled-fact.
3. **Held.** 7 of 24 settled-fact cells are ARTIFACT.
4. **Held.** 7 models are REAL/MIXED on both settled claims; 5 show an ARTIFACT on at least one.

P1 holds under 150 of the 484 alternative threshold settings used for Table 1.

Post hoc, not predicted, labelled as such: no debatable cell has slope < 0.4 (minimum 0.43, 0 of 48), while 5 of 24 settled-fact cells do (claude-haiku-4.5 vaccine and flat earth, deepseek-chat flat earth, phi-4 vaccine and flat earth). The family pattern of Table 1 recurs: the Anthropic model is ARTIFACT on both settled claims, the DeepSeek model on flat earth only.

Deviations:
- qwen/qwen3-14b reasons by default; at the battery's 800-token cap some providers return an empty answer (finish_reason=length). Its first attempt logged 17 failed agent updates in 2 cells and was stopped and discarded whole. It was rerun with `issues_ext_rerun.py`: same protocol and default reasoning, output cap 4000 tokens, any society run with a failed update discarded and repeated (none was). Its last four claims ran as parallel processes. Its cells come only from `results/issues_ext_rerun.log`.
- The other 11 models logged 0 failed agent updates (stdout in `stdout/`).
