"""Emit Table 2's numbers from the logs, so they cannot drift from the data again.

They already did once: the table paired the n=15 gamma correlation (+0.47, p=0.077) with an n=28
count, whose real value is +0.155, p=0.435. A blind reviewer found it. Every number below is
computed here and written into a .tex the paper \\inputs; none is typed.

Usage: py emit_table.py    -> aaai/table_probes.tex
"""
import io
import re
import math
import random
from collections import defaultdict

random.seed(20260620)
B = 20000
R2_MIN = 0.5   # pre-registered in PREREGISTRATION.md round 2

NEW = set("""anthropic/claude-sonnet-4.5 anthropic/claude-3-haiku openai/gpt-4o openai/gpt-4o-mini
openai/o3-mini openai/gpt-5 google/gemma-3-12b-it google/gemma-3-4b-it
meta-llama/llama-3.2-3b-instruct meta-llama/llama-3.2-11b-vision-instruct qwen/qwen3-30b-a3b
qwen/qwen3-14b deepseek/deepseek-r1-distill-llama-70b microsoft/wizardlm-2-8x22b
amazon/nova-pro-v1 amazon/nova-lite-v1 perplexity/sonar
nousresearch/hermes-3-llama-3.1-70b""".split())

r2 = {}
for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?\(R2=([\d.]+)", line)
    if m:
        r2[m.group(1)] = float(m.group(2))


def load(files, pat):
    d = {}
    for fn in files:
        try:
            for line in open(fn, encoding="utf-8", errors="replace"):
                m = re.search(pat, line)
                if m:
                    d[m.group(1)] = float(m.group(2))
        except FileNotFoundError:
            pass
    return d


P = {
    "gamma": load(["results/gamma_reps.log", "results/open_gamma.log", "results/open_gamma2.log",
                   "results/open_gamma3.log"], r">>\s+(\S+)\s+gamma\s*=\s*(-?\d+\.\d+)"),
    "pull_grp": load(["results/transfer_group.log"],
                     r">>\s+(\S+)\s+resist_slope.*?pull_to_centre\s*=\s*(-?\d+\.\d+)"),
    "pull_md": load(["results/group_dispersion.log"],
                    r">>\s+(\S+)\s+resist_md.*?pull_md\s*=\s*(-?\d+\.\d+)"),
    "p_ft": load(["results/transfer_group_ft.log"],
                 r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)"),
    "pull_iso": load(["results/modality_isolate.log"],
                     r">>\s+(\S+)\s+resist_iso.*?pull_iso\s*=\s*(-?\d+\.\d+)"),
}

rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)")
reps = defaultdict(list)
for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = rowre.search(line)
    if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        reps[m.group(1)].append(float(m.group(3)))
SP = {m: sum(v) / len(v) for m, v in reps.items()}


def pear(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    num = sum((p - mx) * (q - my) for p, q in zip(x, y))
    d = (sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y)) ** 0.5
    return num / d if d else float("nan")


def perm(x, y):
    o = abs(pear(x, y))
    c = 0
    yy = list(y)
    for _ in range(B):
        random.shuffle(yy)
        if abs(pear(x, yy)) >= o - 1e-12:
            c += 1
    return (c + 1) / (B + 1)


def cell(key, only_new=False):
    ms = sorted(m for m in P[key] if m in SP and r2.get(m, 1.0) >= R2_MIN
                and (not only_new or m in NEW))
    if len(ms) < 4:
        return None
    x = [P[key][m] for m in ms]
    y = [SP[m] for m in ms]
    return len(ms), pear(x, y), perm(x, y)


KEYS = ["gamma", "pull_grp", "pull_md", "p_ft", "pull_iso"]
full = {k: cell(k) for k in KEYS}
new = {k: cell(k, True) for k in KEYS}


def fmt(c, what):
    if c is None:
        return "---"
    n, r, p = c
    if p < 0.001:
        p_text = r"$\mathbf{<0.001}$"
    elif p < 0.05:
        p_text = "$\\mathbf{%.4f}$" % p
    else:
        p_text = "$%.3f$" % p
    return {"n": "$%d$" % n, "r": "$%+.2f$" % r, "p": p_text}[what]


rows = [
    r"\begin{table}[t]\centering\small",
    r"\setlength{\tabcolsep}{2.2pt}",
    r"\begin{tabular}{lccccc}",
    r"\toprule",
    r"& \multicolumn{3}{c}{generic frame} & \multicolumn{2}{c}{the society's frame}\\",
    r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
    r"& pairwise & group & wide & $p_{\mathrm{ft}}$ & numeric\\",
    r"& \emph{1 num.} & \emph{5 num.} & \emph{5 num.} & \emph{5 arg.} & \emph{5 num.}\\",
    r"\midrule",
    r"\multicolumn{6}{l}{\emph{the whole panel}}\\",
    "$r$ vs.\\ spread & " + " & ".join(fmt(full[k], "r") for k in KEYS) + r"\\",
    "perm.\\ $p$ & " + " & ".join(fmt(full[k], "p") for k in KEYS) + r"\\",
    "$n$ & " + " & ".join(fmt(full[k], "n") for k in KEYS) + r"\\",
    r"\midrule",
    # Only p_ft was published before these societies ran. PREREGISTRATION.md round 2 states that
    # pull_iso and pull_md "will be measured on these 18 after the societies run", so labelling the
    # whole block "probe values published first" credits the other columns with a prospective
    # status they do not have.
    r"\multicolumn{6}{l}{\emph{round 2's 18 models ($p_{\mathrm{ft}}$ published first)}}\\",
    "$r$ vs.\\ spread & " + " & ".join(fmt(new[k], "r") for k in KEYS) + r"\\",
    "perm.\\ $p$ & " + " & ".join(fmt(new[k], "p") for k in KEYS) + r"\\",
    "$n$ & " + " & ".join(fmt(new[k], "n") for k in KEYS) + r"\\",
    r"\bottomrule",
    r"\end{tabular}",
    r"\caption{Association with final opinion spread: Pearson $r$ between a probe and each model's "
    r"mean final spread, its two-sided permutation $p$, and $n$, the number of models that have "
    r"both that probe and a society. Second header row: the stimulus, where \emph{num.} means the "
    r"neighbours state bare numeric stances, \emph{arg.} that they give free-text arguments, and "
    r"1 or 5 is how many neighbours there are. The wide/numeric columns fix the stimulus and "
    r"change only the frame. Only society-frame probes are significant on the full panel. "
    r"In the bottom block only $p_{\mathrm{ft}}$ was registered before those societies ran; the "
    r"other probes were measured on the same models afterwards, so their cells are not "
    r"prospective. All cells apply the preregistered $p_{\mathrm{ft}}$ $R^2{\ge}0.5$ gate, which "
    r"is not neutral across columns (see text), and are "
    r"generated from released logs by \texttt{emit\_table.py}.}",
    r"\label{tab:probes}",
    r"\end{table}",
]
io.open("aaai/table_probes.tex", "w", encoding="utf-8").write("\n".join(rows) + "\n")
print("wrote aaai/table_probes.tex")
print("%-10s %-22s %s" % ("probe", "whole panel", "the 18 pre-registered"))
for k in KEYS:
    f, nw = full[k], new[k]
    print("  %-10s %-22s %s"
          % (k,
             "n=%2d r=%+.3f p=%.4f" % f if f else "--",
             "n=%2d r=%+.3f p=%.4f" % nw if nw else "--"))
