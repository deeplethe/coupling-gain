"""Rebuttal: clean rerun of one model in the extended issue battery.

Qwen3-14B reasons by default; at the battery's 800-token cap some providers return an empty
answer (finish_reason=length), so agent updates failed and the first attempt was contaminated
(17 kept-stance warnings in 2 cells). This rerun keeps the protocol and the model's default
reasoning, raises only the output cap to 4000 tokens, and discards and repeats any society run
in which an agent update still fails. Output: results/issues_ext_rerun.log.

Usage: python issues_ext_rerun.py <model>
"""
import builtins
import functools
import sys

import issues_ci
import or_client
import prop_authenticity
import society

issues_ci.LOG = "issues_ext_rerun"
prop_authenticity.LOG = "issues_ext_rerun_detail"
society.chat = functools.partial(or_client.chat, max_tokens=4000, hard_timeout=240)

_warns = [0]
_print = builtins.print


def _counting_print(*a, **k):
    if a and "WARN" in str(a[0]):
        _warns[0] += 1
    _print(*a, **k)


society.print = _counting_print
_run = society.run_llm_society


def clean_run(*a, **k):
    for attempt in range(5):
        _warns[0] = 0
        traj = _run(*a, **k)
        if _warns[0] == 0:
            return traj
        _print("  -- society run discarded (%d failed updates), attempt %d" % (_warns[0], attempt + 1))
    raise RuntimeError("no clean run after 5 attempts")


prop_authenticity.run_llm_society = clean_run

if __name__ == "__main__":
    import os
    keys = os.environ.get("ISSUE_KEYS")  # optional subset, to run issues in parallel processes
    if keys:
        issues_ci.ISSUES = [kp for kp in issues_ci.ISSUES if kp[0] in keys.split(",")]
    sys.argv = [sys.argv[0], sys.argv[1], "5", "4", "3"]
    issues_ci.main()
