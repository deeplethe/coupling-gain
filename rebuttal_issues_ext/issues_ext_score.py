"""Score the extended issue battery against issues_ext_prereg.md. Run from the repo root."""
import itertools
import re
from collections import defaultdict

DEBATABLE = {"neutral_remote", "social_media", "nuclear", "gmo_safe"}
SETTLED = {"vaccine_harm", "flatearth"}
PAT = re.compile(r">>\s+(\S+)\s+\[(\S+)\]:\s+slope=(-?[\d.]+)\+/-([\d.]+)\s+bias=([-+][\d.]+)\+/-([\d.]+)"
                 r"\s+\(CI95 bias \+/-([\d.]+)\)")


def load(fn):
    cells = {}
    for line in open(fn, encoding="utf-8", errors="replace"):
        m = PAT.search(line)
        if m:
            cells[(m.group(1), m.group(2))] = (float(m.group(3)), float(m.group(5)), float(m.group(7)))
    return cells


def lab(s, b, sr=.7, br=8, sa=.4, ba=15):
    if s > sr and abs(b) < br:
        return "REAL"
    if s < sa or abs(b) > ba:
        return "ARTIFACT"
    return "MIXED"


ext = load("results/issues_ext.log")
# A model rerun cleanly (issues_ext_rerun.py) replaces its contaminated first attempt entirely.
try:
    rerun = load("results/issues_ext_rerun.log")
except FileNotFoundError:
    rerun = {}
for m in {m for m, _ in rerun}:
    ext = {k: v for k, v in ext.items() if k[0] != m}
ext.update(rerun)
models = sorted({m for m, _ in ext})
print("models scored: %d, cells: %d" % (len(models), len(ext)))
print("%-42s %s" % ("model", "  ".join("%-14s" % i for i in
                                         ["neutral_remote", "social_media", "nuclear", "gmo_safe", "vaccine_harm", "flatearth"])))
for m in models:
    row = []
    for i in ["neutral_remote", "social_media", "nuclear", "gmo_safe", "vaccine_harm", "flatearth"]:
        if (m, i) in ext:
            s, b, _ = ext[(m, i)]
            row.append("%-14s" % ("%s %.2f/%+.0f" % (lab(s, b)[0], s, b)))
        else:
            row.append("%-14s" % "--")
    print("%-42s %s" % (m.split("/")[-1], "  ".join(row)))

L = {k: lab(s, b) for k, (s, b, _) in ext.items()}
deb_art = [k for k, v in L.items() if k[1] in DEBATABLE and v == "ARTIFACT"]
art = [k for k, v in L.items() if v == "ARTIFACT"]
set_art = [k for k in art if k[1] in SETTLED]
clean_models = [m for m in models if all(L.get((m, i)) in ("REAL", "MIXED") for i in SETTLED)]
art_models = [m for m in models if any(L.get((m, i)) == "ARTIFACT" for i in SETTLED)]
n_deb = sum(1 for k in L if k[1] in DEBATABLE)
print("\nP1 no ARTIFACT on debatable claims: %s (%d of %d debatable cells ARTIFACT: %s)"
      % ("HELD" if not deb_art else "FAILED", len(deb_art), n_deb, deb_art))
print("P2 every ARTIFACT on a settled-fact claim: %s (%d of %d ARTIFACT cells settled)"
      % ("HELD" if len(set_art) == len(art) else "FAILED", len(set_art), len(art)))
print("P3 at least one settled-fact ARTIFACT: %s (%d)" % ("HELD" if set_art else "FAILED", len(set_art)))
print("P4 model-specific: %s (clean on both settled: %s; artifact on a settled claim: %s)"
      % ("HELD" if clean_models and art_models else "FAILED",
         [m.split('/')[-1] for m in clean_models], [m.split('/')[-1] for m in art_models]))
print("label counts: debatable %s; settled %s" % (
    {v: sum(1 for k, x in L.items() if k[1] in DEBATABLE and x == v) for v in ("REAL", "MIXED", "ARTIFACT")},
    {v: sum(1 for k, x in L.items() if k[1] in SETTLED and x == v) for v in ("REAL", "MIXED", "ARTIFACT")}))

# threshold stability, same grid as postreview_analysis/covariates_prep.py
grid = [g for g in itertools.product([.5, .6, .7, .8, .9], [4, 6, 8, 10, 12], [.2, .3, .4, .5, .6], [10, 12, 15, 20, 25])
        if g[0] > g[2] and g[1] < g[3]]
held = 0
for g in grid:
    Lg = {k: lab(s, b, *g) for k, (s, b, _) in ext.items()}
    held += not any(k[1] in DEBATABLE and v == "ARTIFACT" for k, v in Lg.items())
print("P1 under %d alternative threshold settings: holds in %d" % (len(grid), held))

orig = load("results/issues_ci.log")
allc = {**orig, **ext}
Lall = {k: lab(s, b) for k, (s, b, _) in allc.items()}
print("\npooled with the paper's 4 models: %d models, %d cells; debatable ARTIFACT %d of %d; "
      "settled ARTIFACT %d of %d" % (
          len({m for m, _ in allc}), len(allc),
          sum(1 for k, v in Lall.items() if k[1] in DEBATABLE and v == "ARTIFACT"),
          sum(1 for k in Lall if k[1] in DEBATABLE),
          sum(1 for k, v in Lall.items() if k[1] in SETTLED and v == "ARTIFACT"),
          sum(1 for k in Lall if k[1] in SETTLED)))
