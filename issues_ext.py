"""Rebuttal: the Table 1 issue battery (issues_ci.py, unchanged) on further panel models.

Only the log names differ, so the extension never mixes with the paper's own logs:
per-cell verdicts -> results/issues_ext.log, per-run detail -> results/issues_ext_detail.log.
Predictions: rebuttal_issues_ext/issues_ext_prereg.md (committed before any run).

Usage: python issues_ext.py <model>        (K=5, N=4, rounds=3 as in the paper)
"""
import sys

import issues_ci
import prop_authenticity

issues_ci.LOG = "issues_ext"
prop_authenticity.LOG = "issues_ext_detail"

if __name__ == "__main__":
    sys.argv = [sys.argv[0], sys.argv[1], "5", "4", "3"]
    issues_ci.main()
