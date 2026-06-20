"""Pre-submission QA for the arXiv package. Checks cross-refs, citations, figure files,
stale/overclaim terms, tarball contents, abstract.txt counts, and aaai anonymization."""
import os
import re
import tarfile

A = "arxiv"
tex = open(os.path.join(A, "paper.tex"), encoding="utf-8", errors="replace").read()
ok = []
bad = []


def chk(cond, msg):
    (ok if cond else bad).append(msg)


# 1. \ref targets all have \label
labels = set(re.findall(r"\\label\{([^}]*)\}", tex))
refs = set(re.findall(r"\\(?:ref|autoref|eqref|cref)\{([^}]*)\}", tex))
missing_ref = refs - labels
chk(not missing_ref, "cross-refs: every \\ref has a \\label" + ("" if not missing_ref else f" -- MISSING {missing_ref}"))

# 2. \cite keys all have \bibitem
bibitems = set(re.findall(r"\\bibitem\{([^}]*)\}", tex))
cited = set()
for grp in re.findall(r"\\cite\{([^}]*)\}", tex):
    cited |= {c.strip() for c in grp.split(",")}
missing_cite = cited - bibitems
chk(not missing_cite, "citations: every \\cite has a \\bibitem" + ("" if not missing_cite else f" -- MISSING {missing_cite}"))
unused = bibitems - cited
chk(True, f"  (info) {len(bibitems)} bibitems, {len(cited)} cited, {len(unused)} uncited{(': '+str(unused)) if unused else ''}")

# 3. every \includegraphics file exists in arxiv/
figs = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", tex)
missing_fig = [f for f in figs if not os.path.exists(os.path.join(A, f))]
chk(not missing_fig, f"figures: all {len(figs)} \\includegraphics files present" + ("" if not missing_fig else f" -- MISSING {missing_fig}"))

# 4. stale / overclaim terms
for term, label in [(r"\b0\.45\b", "stale 0.45"), (r"N\{=\}20|complete/spread/N20", "N=20 leftover"),
                    (r"characterization theorem", "'characterization theorem'"),
                    (r"\\textbf\{debunk\}|the Chuang debunk|Debunk battery|This\s*\n?debunks", "aggressive 'debunk'"),
                    (r"falsify additivity", "overclaim 'falsify additivity'"),
                    (r"yangdongxu@deeplethe|cibr", "wrong email/affiliation")]:
    hits = re.findall(term, tex)
    chk(not hits, f"no {label}" + ("" if not hits else f" -- FOUND {len(hits)}"))

# 5. author block (named, gmail, DeepLethe)
chk("wayland0916@gmail.com" in tex and "DeepLethe" in tex, "author block: DeepLethe + gmail present")

# 6. key numbers present (sanity that the headline claims are in the text)
for s, lab in [("0.008", "p=0.008 (p_ft<->spread)"), ("-0.70", "r/rho -0.70"),
               ("-0.48", "gamma<->p_ft rho=-0.48 (n=15)"), ("p{=}0.07", "suggestive p=0.07"),
               ("leave-one-model-out", "leave-one-out reported")]:
    chk(s in tex, f"headline number present: {lab}" + ("" if s in tex else " -- MISSING"))

# 7. tarball contents
tb = "arxiv_submission.tar.gz"
if os.path.exists(tb):
    names = tarfile.open(tb).getnames()
    exp = {"paper.tex"} | {f"fig{i}_" for i in range(1, 8)}
    has_tex = "paper.tex" in names
    has_figs = sum(1 for n in names if n.endswith(".pdf") and n.startswith("fig"))
    junk = [n for n in names if n.endswith((".aux", ".log", ".out", ".pdf")) and not n.startswith("fig")]
    chk(has_tex and has_figs == 7 and not junk,
        f"tarball: paper.tex + {has_figs}/7 figs, no junk{(' -- JUNK '+str(junk)) if junk else ''}")
    chk(True, f"  (info) tarball files: {names}")
else:
    chk(False, "tarball MISSING")

# 8. abstract.txt counts
ab = open(os.path.join(A, "abstract.txt"), encoding="utf-8", errors="replace").read()
chk("13 pages" in ab and "7 figures" in ab, "abstract.txt: 13 pages, 7 figures")
chk("cs.CL" in ab and "cs.MA" in ab, "abstract.txt: categories cs.CL + cs.MA")

# 9. aaai anonymization
aaai = open(os.path.join("aaai", "paper.tex"), encoding="utf-8", errors="replace").read()
leak = [t for t in ["wayland", "gmail", "deeplethe", "DeepLethe", "Dongxu", "Correspondence"] if t in aaai]
chk(not leak, "aaai anonymized (no identity leak)" + ("" if not leak else f" -- LEAK {leak}"))
chk("Anonymous Author" in aaai, "aaai has Anonymous Author(s)")

print("PASS:")
for m in ok:
    print("  [x] " + m)
if bad:
    print("\nFAIL:")
    for m in bad:
        print("  [!] " + m)
else:
    print("\nALL CHECKS PASSED")
