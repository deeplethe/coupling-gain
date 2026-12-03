# When Is Emergent Consensus Real?

Code, per-run logs and extended version for

> **When Is Emergent Consensus Real? Frame-Matched Coupling and a Validity
> Diagnostic for LLM Agent Societies**
> Dongxu Yang (DeepLethe). *AAAI-27, Main Technical Track.*

The paper asks what can be said about an LLM agent society *before* it is run.

1. **A frame-matched group pull, `p_ft`.** A counterfactual response coefficient
   measured on a single model in the target interaction's own role, scale,
   question and response format. It is committed, together with the scoring
   rule, before the society is run. Across 45 models from 12 families it orders
   how much disagreement survives (r = -0.65; family-level interval
   [-0.90, -0.17]; within-family r = -0.69). It does not classify which
   societies converge.
2. **A (slope, bias) validity diagnostic.** With randomized initial conditions it
   asks what a low-spread outcome is anchored to: the agents' starting
   opinions, or a prior the model brings to the topic.

[`extended_version.pdf`](extended_version.pdf) is the extended version the paper
links to: full protocols, prompts, per-model tables, and the experiments added
after review.

This repository was first released in June 2026 with an earlier preprint of the
same project (16 models, a single-agent coupling gain as the headline). That
state is the first two commits. The paper's claims changed with the larger,
pre-registered study; where the two disagree, this version is the one to cite.

---

## Setup

Python 3.9+. Every experiment and every statistic uses the standard library
only: bootstrap intervals and permutation tests are hand-rolled.

```bash
pip install -r requirements.txt     # figures only
cp .env.example .env                # only needed to call models
```

Running the probes calls paid models through [OpenRouter](https://openrouter.ai).
`or_client.py` reads the key from `.env`, which is git-ignored. **None of the
analysis below needs a key**: `results/*.log` are the raw per-run records, and
the analysis scripts read them directly.

---

## Re-deriving the paper's numbers

Run from the repository root.

| What | Script | Reads |
|---|---|---|
| Every number macro in the paper | `emit_macros.py` -> `aaai/numbers.tex` | `results/*` |
| Probe comparison table | `emit_table.py` -> `aaai/table_probes.tex` | `results/*` |
| `p_ft` vs. final spread, permutation test | `correlate.py` | `results/transfer_*` |
| Family clustering, effective-n interval, within-family r | `family_robust.py`, `within_family.py` | `results/*` |
| Frame decomposition (role / scale / question / format) | `frame_decompose.py`, `frame_stats.py`, `twobytwo.py` | `results/*` |
| Prospective round of unmeasured models | `round2.py`, `recheck_r2.py` | `results/*` |
| Second initial dispersion, personas, second topic | `initspread_check.py`, `persona_check.py`, `crosstopic_stats.py` | `results/*` |
| (slope, bias) diagnostic on the issue battery | `issues_ci.py`, `panel_diagnostic.py` | `results/issues_*`, `results/panel_diagnostic*` |
| Single-agent gain, backfire, induced polarization | `bootstrap_ci.py`, `backfire.py`, `induced_reps.py` | `results/gamma_reps.log`, `results/backfire.log`, `results/induced_reps.log` |
| Figures 1-8 | `make_figures.py` -> `aaai/fig*.pdf` | `results/*`, `assets/logos` |

Registration records: [`PREREGISTRATION.md`](PREREGISTRATION.md) for the main
study, [`THEORY.md`](THEORY.md) for the docking model and the identity behind
the diagnostic.

### Experiments added after review

Each has a prediction file written before the first run.

| What | Prediction | Runner | Scoring | Raw log |
|---|---|---|---|---|
| 20-agent scale-free societies, registered `p_ft` not refit | `rebuttal_scalefree/scalefree_prereg.md` | `scalefree_society.py` | `rebuttal_scalefree/scalefree_score.py` | `results/scalefree_society.log` |
| Issue battery on 12 further models (2 of 4 predictions held) | `rebuttal_issues_ext/issues_ext_prereg.md` | `issues_ext.py`, `issues_ext_rerun.py` | `rebuttal_issues_ext/issues_ext_score.py` | `results/issues_ext*.log` |
| Motion check, run-level bootstrap for the prospective round | | | `rebuttal_issues_ext/motion_check.py`, `round2_runboot.py` | |
| Threshold stability, family mixed models, covariates | | | `postreview_analysis/` | |

`emit_postreview.py` turns the two scored outputs into the tables of the
extended version (`aaai/postreview.tex`). The recorded output of every scoring
script is committed next to it as `.out`; rerunning the script reproduces it.

---

## Data integrity

An early version of the society loop had a silent-freeze bug: when an API call
returned no content the agent's stance was kept, which fabricated a "hold". The
fix retries, falls back to a second parse, and discards any run with a true
failure rather than filling it in. `audit_frozen.py` is the audit; both the
contaminated and the clean logs are committed
(`results/transfer_converge.log`, `results/transfer_converge_clean.log`).

Logs are append-only (`jot.py`). Superseded runs are kept out of the analysis
by rule, not by deletion, and the rules are in the scripts that read them.

---

## Citation

```bibtex
@inproceedings{yang2027consensus,
  title     = {When Is Emergent Consensus Real? Frame-Matched Coupling and a
               Validity Diagnostic for {LLM} Agent Societies},
  author    = {Yang, Dongxu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

[MIT](LICENSE). Vendor marks in `assets/logos` belong to their owners; see
`assets/logos/ATTRIBUTION.md`.
