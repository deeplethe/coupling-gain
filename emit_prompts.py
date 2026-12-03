"""Emit every prompt the paper's argument turns on, as LaTeX, straight from the source objects.

A reviewer of the second blind panel put it plainly: this paper's entire thesis is that the prompt
frame decides whether a coupling probe predicts a society, and neither the paper nor the
supplement contained the prompts. That is indefensible, and retyping them into the .tex would only
create a second place for them to drift from what actually ran.

So this generates the appendix by importing the live objects. If a prompt changes, the appendix
changes; if someone edits the appendix by hand, the next run overwrites it. The identity checks
printed at the top are the paper's own claims about the prompts, evaluated rather than asserted.

Usage: py emit_prompts.py    -> aaai/prompts_appendix.tex  (\\input by supplement.tex)
"""
import io

import transfer_freetext as ft
import transfer_group_ft as gft
import transfer_group as tg
import gamma_probe as gp
import group_dispersion as gd
import modality_isolate as iso
import transfer_converge_clean as soc


def tex(s):
    """LaTeX-escape a prompt, preserving its line breaks."""
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"),
                 ("#", "\\#"), ("_", "\\_"), ("{", "\\{"), ("}", "\\}"),
                 ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")):
        s = s.replace(a, b)
    return s.replace("\n", "\\\\\n")


CHECKS = [
    ("the society and $p_{\\mathrm{ft}}$ share one system-prompt \\emph{object}",
     ft.AGENT_SYS is soc.AGENT_SYS),
    ("pull$_{\\mathrm{iso}}$ shares it too", iso.AGENT_SYS is soc.AGENT_SYS),
    ("pull$_{\\mathrm{md}}$ does \\emph{not}", gd.SYS != soc.AGENT_SYS),
    ("pull$_{\\mathrm{md}}$ and $p_{\\mathrm{ft}}$ are on the same proposition",
     gd.PROP.strip() == ft.CLAIM.strip()),
    ("pull$_{\\mathrm{grp}}$ is \\emph{not} (it is the remote-work claim)",
     tg.PROP.strip() != ft.CLAIM.strip()),
]

BLOCKS = [
    ("The society's frame", "Used verbatim by the societies, by $p_{\\mathrm{ft}}$, and by "
     "pull$_{\\mathrm{iso}}$ --- the same Python object, not a copy.", ft.AGENT_SYS),
    ("The generic frame, pairwise ($\\gamma$)", "The field-standard protocol.",
     gp.SYS if hasattr(gp, "SYS") else gp.AGENT_SYS),
    ("The generic frame, group (pull$_{\\mathrm{grp}}$, pull$_{\\mathrm{md}}$)",
     "Note the scale: agreement with a claim, not a share of a budget. A stance of $50$ does not "
     "mean the same thing here as it does above.", tg.SYS),
]

out = [r"""\section{The prompts}
Every prompt below is emitted directly from the objects the experiments import
(\texttt{emit\_prompts.py}); none is retyped. The paper argues that the frame decides whether a
probe predicts, so the frames are the paper's primary data and belong here in full.

\paragraph{Claims about the prompts, evaluated rather than asserted.}
\begin{itemize}"""]
for label, val in CHECKS:
    out.append(r"\item %s: \texttt{%s}" % (label, "True" if val else "False"))
out.append(r"\end{itemize}")

for title, note, body in BLOCKS:
    out.append(r"\paragraph{%s}" % title)
    out.append(note)
    out.append(r"\begin{quote}\small\ttfamily")
    out.append(tex(body))
    out.append(r"\end{quote}")

out.append(r"\paragraph{The five free-text neighbours ($p_{\mathrm{ft}}$)}")
out.append(r"Judged stances ${\approx}[9,15,50,68,90]$ (four judges, \texttt{judge\_ablation.log}).")
out.append(r"\begin{quote}\small\ttfamily")
for i, m in enumerate(ft.NEIGHBORS):
    out.append(r"\textbf{[%d]} %s\\[2pt]" % (i + 1, tex(m)))
out.append(r"\end{quote}")

out.append(r"\paragraph{The same five neighbours, as pull$_{\mathrm{iso}}$ renders them}")
out.append(r"""Bare stances at the same judged values, in the society's own round-1 message format.
This is the \emph{only} difference between $p_{\mathrm{ft}}$ and pull$_{\mathrm{iso}}$: what a
neighbour says. Everything else --- system prompt, question, rendering, topic, grid --- is
identical.""")
out.append(r"\begin{quote}\small\ttfamily")
for i, m in enumerate(iso.NEIGHBORS_NUM):
    out.append(r"\textbf{[%d]} %s\\" % (i + 1, tex(m)))
out.append(r"\end{quote}")

io.open("aaai/prompts_appendix.tex", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("wrote aaai/prompts_appendix.tex")
for label, val in CHECKS:
    print("  %-62s %s" % (label.replace("\\emph{", "").replace("}", "").replace("$", ""), val))
