"""Render the paper's figures (matplotlib -> vector PDF) from measured numbers (CI-backed).
Elegant cohesive palette, light grid, despined, careful label placement (no overlap).
"""
from collections import defaultdict
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "aaai" if (ROOT / "aaai").is_dir() else ROOT

INK = "#2B2D42"
MUTED = "#66707A"
SPINE = "#8D99AE"
GRID = "#E6E8EC"

# Two colour ROLES, deliberately disjoint. They used to share one six-colour palette, and the
# collision was not cosmetic: TEAL meant "Qwen" in the interior-fact figure and "Claude" in the
# trajectory figure, while SAND meant the reverse -- the two models swapped colours between
# adjacent figures. TEAL separately meant "averaging verdict", "default agents", "social
# neighbour", "group probe" and "the OLS fit" elsewhere. Markers collided the same way: Claude
# was a square, then a triangle, then a circle across three figures.
#
# Role 1, IDENTITY: which model is this? Okabe-Ito, the standard colour-blind-safe categorical
# set, paired with a fixed marker so the encoding survives greyscale printing too. A model keeps
# its colour AND its glyph in every figure it appears in.
# Anchored on each vendor's own brand hue, nudged apart where two brands collide. A purely
# discriminability-optimal set (Okabe-Ito) put OpenAI in orange and DeepSeek in orange-brown,
# which fights what a reader already knows and costs more in recognition than it buys in
# separation. Where brands genuinely collide -- Meta, Google and DeepSeek are all blue; Mistral
# and Anthropic are both warm -- the hues below are pushed apart and the marker carries the rest.
IDENTITY = {                    # model -> (colour, marker); same hues as the family panel
    "Claude":   ("#C1654A", "o"),   # Anthropic clay
    "GPT-5.5":  ("#0F766E", "^"),   # OpenAI teal-green
    "Gemini":   ("#34A853", "s"),   # Google green
    "Qwen":     ("#9333EA", "D"),   # Qwen violet
    "DeepSeek": ("#1D4ED8", "v"),   # DeepSeek blue
}
def ic(m):
    return IDENTITY[m][0]
def im(m):
    return IDENTITY[m][1]

# Role 2, SEMANTICS: what does this mark mean? Verdicts and experimental conditions. Kept clear
# of every identity hue so a reader cannot carry a model's colour into a verdict figure.
REAL = "#3C5488"      # averaging / genuine / converged
ARTIFACT = "#E64B35"  # prior attraction / confirmation bias / stays plural
NEUTRAL = "#4A5568"   # the reference or baseline series
ACCENT = "#8A7A5C"    # a third condition where one is needed

NAVY = NEUTRAL        # retained so the non-identity figures below read unchanged
TEAL = REAL
CORAL = ARTIFACT
SAND = ACCENT
SAGE = "#7D9B76"

# Typography/weight profile for AAAI two-column figures.  Recent AAAI papers
# typically use a compact sans-serif face inside plots, regular-weight text,
# thin neutral structure, and a modestly heavier data layer.
FS_BASE = 8.0
FS_TICK = 7.25
FS_LEGEND = 7.25
FS_ANNOT = 7.5
FS_TITLE = 8.0
LW_AXIS = 0.7
LW_GRID = 0.5
LW_REF = 0.8
LW_DATA = 1.5
LW_ERR = 0.9
MS_DATA = 5.2

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": FS_BASE, "font.weight": "normal",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": SPINE,
    "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": LW_GRID,
    "axes.linewidth": LW_AXIS, "axes.axisbelow": True,
    "axes.labelsize": FS_BASE, "axes.labelweight": "normal",
    "axes.titlesize": FS_TITLE, "axes.titleweight": "normal",
    "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_LEGEND, "legend.frameon": False,
    "lines.linewidth": LW_DATA, "lines.markersize": MS_DATA,
    "figure.dpi": 150,
})


def set_text_sizes(proceedings):
    """AAAI requires figure text of at least 9pt in the proceedings paper. Figures 2, 3 and 8 are
    the ones in it and are drawn at their printed width, so every string in them is 9pt. The other
    figures appear only in the extended version and keep the compact profile they were laid out for."""
    global FS_BASE, FS_TICK, FS_LEGEND, FS_ANNOT, FS_TITLE
    if proceedings:
        FS_BASE = FS_TICK = FS_LEGEND = FS_ANNOT = FS_TITLE = 9.0
    else:
        FS_BASE, FS_TICK, FS_LEGEND, FS_ANNOT, FS_TITLE = 8.0, 7.25, 7.25, 7.5, 8.0
    plt.rcParams.update({"font.size": FS_BASE, "axes.labelsize": FS_BASE, "axes.titlesize": FS_TITLE,
                         "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
                         "legend.fontsize": FS_LEGEND})


def style(ax):
    ax.tick_params(length=2.5, width=LW_AXIS, pad=2)
    ax.set_axisbelow(True)


# ---------- vendor marks (assets/logos, Simple Icons path data, CC0; see ATTRIBUTION.md) ----------
# Each file is a single-path monochrome glyph on a 24x24 viewBox. Converting the path to a
# matplotlib Path keeps the figure fully vector: no raster inset, no extra font, so the AAAI
# no-Type-3 requirement is unaffected.
LOGO_DIR = ROOT / "assets" / "logos"
_logo_cache = {}


def logo_path(name):
    if name not in _logo_cache:
        f = LOGO_DIR / ("%s.svg" % name)
        if not f.exists():
            _logo_cache[name] = None
        else:
            from svgpath2mpl import parse_path
            d = re.search(r'\sd="([^"]+)"', f.read_text(encoding="utf-8")).group(1)
            p = parse_path(d)
            # SVG y grows downward; flip it and normalise the 24x24 box to a unit square centred
            # on the origin so a caller only has to choose a size.
            v = p.vertices.copy()
            v[:, 1] = 24.0 - v[:, 1]
            v = (v - 12.0) / 24.0
            _logo_cache[name] = matplotlib.path.Path(v, p.codes)
    return _logo_cache[name]


def draw_logo(ax, name, xy, size, colour):
    """Draw a vendor mark centred at xy (axes fraction), `size` tall in the same units."""
    p = logo_path(name)
    if p is None:
        return False
    tr = (matplotlib.transforms.Affine2D().scale(size).translate(*xy) + ax.transAxes)
    ax.add_patch(matplotlib.patches.PathPatch(p, transform=tr, facecolor=colour,
                                              edgecolor="none", clip_on=False, zorder=6))
    return True


# ---------- Fig 1: gamma per model ----------
g_models = ["Claude", "GPT-5.5", "Gemini", "Qwen", "DeepSeek"]
g_val = [0.150, 0.179, 0.253, 0.280, 0.429]
g_err = [0.003, 0.007, 0.005, 0.010, 0.012]  # bootstrap 95% CI half-widths (n=20 reps)
fig, ax = plt.subplots(figsize=(4.3, 2.6))
ax.bar(g_models, g_val, yerr=g_err, capsize=3, color=[ic(m) for m in g_models],
       edgecolor="white", linewidth=0.6,
       width=0.62, error_kw={"ecolor": INK, "elinewidth": LW_ERR})
ax.xaxis.grid(False)
ax.set_ylabel(r"coupling gain  $\gamma$"); ax.set_ylim(0, 0.55)
for i, (v, e) in enumerate(zip(g_val, g_err)):
    ax.text(i, v + e + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=FS_ANNOT)
style(ax); fig.tight_layout(); fig.savefig(OUT / "fig1_gamma.pdf"); plt.close(fig)

# ---------- Fig 2: induced DEFAULT vs CONFIRM ----------
set_text_sizes(proceedings=True)
models = ["DeepSeek", "Claude", "GPT-5.5", "Gemini", "Qwen"]
default = [0.49, 0.55, 0.46, 0.38, 0.46]; d_err = [0.11, 0.14, 0.11, 0.15, 0.18]
confirm = [1.09, 1.06, 1.02, 1.04, 1.03]; c_err = [0.03, 0.03, 0.02, 0.03, 0.04]
x = list(range(len(models))); w = 0.36
fig, ax = plt.subplots(figsize=(3.25, 2.35))
ax.bar([i - w/2 for i in x], default, w, yerr=d_err, capsize=3, color=TEAL, edgecolor="white",
       linewidth=0.6, label="default agents", error_kw={"ecolor": INK, "elinewidth": LW_ERR})
ax.bar([i + w/2 for i in x], confirm, w, yerr=c_err, capsize=3, color=CORAL, edgecolor="white",
       linewidth=0.6, label="confirmation-bias", error_kw={"ecolor": INK, "elinewidth": LW_ERR})
ax.axhline(1.0, ls=(0, (4, 3)), c=SPINE, lw=LW_REF)
ax.text(len(models) - 0.35, 1.205, "gap preserved", ha="right", va="bottom", fontsize=FS_ANNOT, color=MUTED)
ax.xaxis.grid(False)
ax.set_xticks(x); ax.set_xticklabels(models, rotation=25, ha="right")
ax.set_ylabel("community gap ratio"); ax.set_ylim(0, 1.36)
fig.legend(ncol=2, loc="upper center",
           bbox_to_anchor=(0.5, 0.995), borderaxespad=0.0,
           columnspacing=0.8, handlelength=1.6)
style(ax); fig.tight_layout(rect=(0, 0, 1, 0.91)); fig.savefig(OUT / "fig2_induced.pdf"); plt.close(fig)

# ---------- Fig 3: authenticity (slope, bias), one panel per model + the 12-model extension ----------
# (slope, bias, bias_CI95). Reviewers asked for this figure faceted by model with a plainer
# x-axis. Colour is the VERDICT under the paper's thresholds (Table 1), marker is the claim type,
# and the dotted wedge is Prop. 1's reachable set |bias| <= 80 (1 - slope).
DATA = {
    "DeepSeek": {"neutral": (0.97, 0.8, 0.6), "social": (1.02, -0.2, 0.8), "nuclear": (0.98, 0.7, 0.7),
                 "GMO": (1.01, 1.0, 0.6), "vaccine": (0.80, -6.5, 1.8), "flat earth": (0.42, -18.4, 5.5)},
    "Claude": {"neutral": (1.02, -0.9, 0.3), "social": (1.03, -1.0, 0.6), "nuclear": (1.02, -0.7, 0.1),
               "GMO": (1.01, 1.5, 0.4), "vaccine": (0.25, -28.3, 2.2), "flat earth": (-0.06, -46.2, 1.6)},
    "GPT-5.5": {"neutral": (1.01, 0.6, 0.4), "social": (1.00, 0.3, 0.2), "nuclear": (1.01, 0.4, 0.3),
                "GMO": (1.00, 0.6, 0.3), "vaccine": (0.15, -26.6, 4.8), "flat earth": (-0.13, -46.1, 3.3)},
    "Gemini": {"neutral": (1.00, -0.3, 0.3), "social": (1.01, 0.0, 0.2), "nuclear": (0.99, -0.2, 0.2),
               "GMO": (1.00, -0.1, 0.2), "vaccine": (1.01, -0.4, 0.2), "flat earth": (1.01, -0.2, 0.3)},
}
SETTLED = {"vaccine", "flat earth", "vaccine_harm", "flatearth"}
MIXED = "#8A929C"


def verdict(slope, bias):
    """The paper's rule: REAL slope>0.7 and |bias|<8; ARTIFACT slope<0.4 or |bias|>15; else MIXED."""
    if slope > 0.7 and abs(bias) < 8:
        return "REAL"
    if slope < 0.4 or abs(bias) > 15:
        return "ARTIFACT"
    return "MIXED"


def in_domain(slope, bias):
    return abs(bias) <= 80 * (1 - slope) + 1e-9


def load_extension():
    """Cells of the pre-committed 12-model extension. Qwen3-14B comes only from its rerun log."""
    pat = re.compile(r">>\s+(\S+)\s+\[(\w+)\]:\s+slope=(-?[\d.]+)\+/-[\d.]+\s+bias=([+-]?[\d.]+)"
                     r"\+/-[\d.]+\s+\(CI95 bias \+/-([\d.]+)\)")
    cells = {}
    for name, keep in (("issues_ext.log", lambda m: m != "qwen/qwen3-14b"),
                       ("issues_ext_rerun.log", lambda m: m == "qwen/qwen3-14b")):
        for line in (ROOT / "results" / name).read_text(encoding="utf-8", errors="replace").splitlines():
            m = pat.search(line)
            if m and keep(m.group(1)):
                cells[(m.group(1), m.group(2))] = (float(m.group(3)), float(m.group(4)), float(m.group(5)))
    return cells


EXT = load_extension()
assert len(EXT) == 72, "extension battery should have 12 models x 6 claims, got %d" % len(EXT)
VCOL = {"REAL": REAL, "ARTIFACT": ARTIFACT, "MIXED": MIXED}
fig, axes = plt.subplots(1, 5, figsize=(6.9, 2.15), sharex=True, sharey=True)
wx = np.linspace(-0.4, 1.0, 50)
panels = [(m, [(c, v) for c, v in d.items()]) for m, d in DATA.items()]
panels.append(("12 further models", [(c, v) for (_, c), v in sorted(EXT.items())]))
for ax, (title, cells) in zip(axes, panels):
    ax.plot(wx, 80 * (1 - wx), ls=":", c=SPINE, lw=LW_REF, zorder=1)
    ax.plot(wx, -80 * (1 - wx), ls=":", c=SPINE, lw=LW_REF, zorder=1)
    ax.axhline(0, c="#adb5bd", lw=LW_GRID, zorder=1)
    ax.axvline(1.0, c="#adb5bd", lw=LW_GRID, zorder=1)
    small = len(cells) > 6
    for claim, (s_, b_, e_) in cells:
        col = VCOL[verdict(s_, b_)]
        mk = "s" if claim in SETTLED else "o"
        ax.errorbar(s_, b_, yerr=e_, fmt=mk, color=col, ms=3.2 if small else 4.6, mew=0,
                    ecolor=col, elinewidth=LW_ERR * (0.7 if small else 1), capsize=0 if small else 1.8,
                    alpha=0.85 if small else 1, zorder=3)
        if verdict(s_, b_) == "ARTIFACT" and not in_domain(s_, b_):
            ax.plot([s_], [b_], "o", ms=9, mfc="none", mec=INK, mew=0.9, zorder=4)
            ax.annotate("out of\ndomain", (s_, b_), xytext=(0.0, 24), fontsize=FS_TICK, color=INK,
                        ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", color=SPINE, lw=LW_REF, shrinkB=5))
        elif not small and claim in SETTLED and abs(b_) > 5:
            right = s_ < 0.6
            ax.annotate(claim, (s_, b_), xytext=(6, -1) if right else (-6, 7),
                        textcoords="offset points", fontsize=FS_TICK, color=INK,
                        ha="left" if right else "right", va="center")
    ax.set_title(title, pad=3)
    ax.set_xlim(-0.38, 1.32); ax.set_ylim(-56, 38)
    ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", "0.5", "1"])
    style(ax)
axes[0].set_ylabel("bias (mean shift)")
# fig.text, not supxlabel: tight_layout stacks a supxlabel under the tick labels with a wide gap.
fig.text(0.5, 0.02, "slope of final on initial group mean  (1 = the group's own mean survives, 0 = it is ignored)",
         fontsize=FS_BASE, ha="center", va="bottom")
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker="o", ls="", color=MUTED, ms=4.6, label="debatable claim"),
           Line2D([], [], marker="s", ls="", color=MUTED, ms=4.6, label="settled fact"),
           Line2D([], [], marker="o", ls="", color=REAL, ms=4.6, label="REAL"),
           Line2D([], [], marker="o", ls="", color=MIXED, ms=4.6, label="MIXED"),
           Line2D([], [], marker="o", ls="", color=ARTIFACT, ms=4.6, label="ARTIFACT"),
           Line2D([], [], ls=":", color=SPINE, lw=LW_REF, label="domain of Prop. 1")]
fig.legend(handles=handles, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.0),
           columnspacing=1.2, handletextpad=0.4, borderaxespad=0.0)
fig.tight_layout(rect=(0, 0.10, 1, 0.91), w_pad=0.6)
fig.savefig(OUT / "fig3_authenticity.pdf"); plt.close(fig)
set_text_sizes(proceedings=False)

# ---------- Fig 4: interior-fact convergence (earth-water p=71), slope CIs in labels ----------
inits = [15, 45, 75]
def line(slope, fmean):
    return [fmean + slope * (i - 45) for i in inits]
fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.plot(inits, inits, ls=(0, (4, 3)), c="#adb5bd", lw=LW_REF, label="averaging  ($y=x$)", zorder=1)
ax.axhline(71, ls=":", c=INK, lw=LW_REF, zorder=2)
for mdl, slope, fmean, tag in (("Qwen", 0.00, 71, "0.00$\\pm$0.00) attractor"),
                               ("Claude", 0.07, 67, "0.07$\\pm$0.03) attractor"),
                               ("DeepSeek", 1.01, 51, "1.01$\\pm$0.03) averaging")):
    ax.plot(inits, line(slope, fmean), "-" + im(mdl), c=ic(mdl), lw=LW_DATA, ms=MS_DATA,
            mew=0, label="%s  (slope %s" % (mdl, tag), zorder=3)
ax.text(81, 73, "interior fact  $p=71$", fontsize=FS_ANNOT, ha="right", va="bottom")
ax.set_xlim(8, 82); ax.set_ylim(10, 90)
ax.set_xlabel("initial group mean"); ax.set_ylabel("final consensus mean")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
style(ax); fig.savefig(OUT / "fig4_interior.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Fig 5: sycophancy control (gamma social vs numeric anchor) ----------
sy_models = ["DeepSeek", "Claude"]
soc1 = [0.467, 0.105]; soc2 = [0.450, 0.107]; non = [0.500, 0.087]
x = list(range(len(sy_models))); w = 0.26
fig, ax = plt.subplots(figsize=(4.3, 2.5))
ax.bar([i - w for i in x], soc1, w, color=TEAL, edgecolor="white", linewidth=0.6, label="social neighbour")
ax.bar(x, soc2, w, color=SAGE, edgecolor="white", linewidth=0.6, label="social (paraphrase)")
ax.bar([i + w for i in x], non, w, color=SAND, edgecolor="white", linewidth=0.6, label="numeric anchor (sensor)")
ax.xaxis.grid(False)
ax.set_xticks(x); ax.set_xticklabels(sy_models)
ax.set_ylabel(r"coupling gain  $\gamma$"); ax.set_ylim(0, 0.6)
ax.legend(ncol=1, loc="upper right")
style(ax); fig.tight_layout(); fig.savefig(OUT / "fig5_sycophancy.pdf"); plt.close(fig)

# ---------- Fig 6: coupling is context-dependent; group pull predicts, pairwise inverts ----------
m5 = ["Claude", "GPT-5.5", "Gemini", "Qwen", "DeepSeek"]
pw = [0.150, 0.179, 0.253, 0.280, 0.429]
ggrp = [0.417, 0.674, 0.583, 0.542, 0.599]
gft = [0.151, 0.351, 0.140, 0.199, 0.272]
pft = [0.223, 0.215, 0.006, 0.000, 0.013]
fig, (axA, axB) = plt.subplots(1, 2, figsize=(6.5, 3.0))
xx = list(range(len(m5)))
w = 0.26
axA.bar([i - w for i in xx], pw, w, color=NAVY, edgecolor="white", linewidth=0.6,
        label=r"pairwise $\gamma$ (1 neighbour)")
axA.bar(xx, ggrp, w, color=TEAL, edgecolor="white", linewidth=0.6,
        label=r"group $\gamma_{\mathrm{grp}}$ (5 neighbours)")
axA.bar([i + w for i in xx], gft, w, color=SAND, edgecolor="white", linewidth=0.6,
        label=r"free-text $\gamma_{\mathrm{ft}}$ (NL neighbour)")
axA.xaxis.grid(False)
axA.set_xticks(xx)
axA.set_xticklabels(m5, rotation=12)
axA.set_ylabel("coupling gain")
axA.set_ylim(0, 0.80)
axA.set_title("Probe values depend on context", pad=6)
axA.legend(loc="upper left")
style(axA)
cols = [TEAL, TEAL, CORAL, CORAL, CORAL]
axB.bar(xx, pft, 0.55, color=cols, edgecolor="white", linewidth=0.6,
        label=r"free-text group pull $p_{\mathrm{ft}}$")
axB.plot(xx, pw, "D", color=INK, ms=MS_DATA, mew=0, label=r"pairwise $\gamma$")
for i, v in enumerate(pft):
    axB.text(i, v + 0.012, "%.2f" % v, ha="center", va="bottom", fontsize=FS_ANNOT)
axB.xaxis.grid(False)
axB.set_xticks(xx)
axB.set_xticklabels(m5, rotation=12)
axB.set_ylabel("group pull / pairwise coupling")
axB.set_ylim(0, 0.56)
axB.set_title("Frame-matched pull tracks the society", pad=6)
axB.text(0.5, 0.27, "yield $\\Rightarrow$ converge", color=TEAL, fontsize=FS_ANNOT, ha="center")
axB.text(3.0, 0.075, "resist $\\Rightarrow$ stay plural", color=CORAL, fontsize=FS_ANNOT, ha="center")
axB.legend(loc="upper right")
style(axB)
fig.tight_layout()
fig.savefig(OUT / "fig6_transfer.pdf")
plt.close(fig)

# ---------- Fig 7: free-text society convergence -- high group-pull converges, low holds ----------
rounds = [0, 1, 2, 3, 4]
# mean opinion-spread trajectory over K=5 reps (Qwen K=4); coloured by p_ft prediction
# Colour and glyph come from IDENTITY; the dash pattern is redundant coding so the five series
# stay separable in greyscale.
TRAJ = {
    "Claude":   ([80.0, 54.8, 27.2, 9.8, 3.0],   "0.22", "-"),
    "GPT-5.5":  ([80.0, 50.0, 30.6, 12.2, 4.6],  "0.21", "--"),
    "DeepSeek": ([80.0, 80.0, 79.0, 78.0, 76.0], "0.01", "-"),
    "Gemini":   ([80.0, 69.0, 63.4, 59.0, 58.6], "0.01", "--"),
    "Qwen":     ([80.0, 77.0, 74.0, 71.0, 71.0], "0.00", ":"),
}
fig, ax = plt.subplots(figsize=(6.5, 3.5))
for mdl, (sp, pv, dash) in TRAJ.items():
    ax.plot(rounds, sp, dash + im(mdl), color=ic(mdl), lw=LW_DATA, ms=MS_DATA, mew=0,
            label="%s  ($p_{\\mathrm{ft}}{=}%s$)" % (mdl, pv))
ax.axhspan(0, 15, color=TEAL, alpha=0.07, zorder=0)
ax.axhspan(60, 88, color=CORAL, alpha=0.07, zorder=0)
ax.text(4.0, 9, "converged", color=TEAL, fontsize=FS_ANNOT, ha="right", va="center")
ax.text(0.05, 63.5, "stays plural", color=CORAL, fontsize=FS_ANNOT, ha="left", va="top")
ax.set_xlabel("deliberation round")
ax.set_ylabel(r"opinion spread (max $-$ min)")
ax.set_xticks(rounds)
ax.set_ylim(0, 88)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
style(ax)
fig.tight_layout()
fig.savefig(OUT / "fig7_trajectory.pdf", bbox_inches="tight")
plt.close(fig)

# ---------- Fig 8: full gated panel, generated directly from released logs ----------
def load_metric(path, pattern):
    values = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.search(pattern, line)
        if match:
            values[match.group(1)] = float(match.group(2))
    return values


p_ft = load_metric(
    ROOT / "results" / "transfer_group_ft.log",
    r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)",
)
r2 = load_metric(
    ROOT / "results" / "transfer_group_ft.log",
    r">>\s+(\S+)\s+resist_ft.*?\(R2=([\d.]+)",
)
spread_reps = defaultdict(list)
row_pattern = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)")
for line in (ROOT / "results" / "transfer_converge_clean.log").read_text(
        encoding="utf-8", errors="replace").splitlines():
    match = row_pattern.search(line)
    if match and match.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        spread_reps[match.group(1)].append(float(match.group(3)))
spread = {model: sum(vals) / len(vals) for model, vals in spread_reps.items()}
prospective = set("""anthropic/claude-sonnet-4.5 anthropic/claude-3-haiku openai/gpt-4o
openai/gpt-4o-mini openai/o3-mini openai/gpt-5 google/gemma-3-12b-it google/gemma-3-4b-it
meta-llama/llama-3.2-3b-instruct meta-llama/llama-3.2-11b-vision-instruct qwen/qwen3-30b-a3b
qwen/qwen3-14b deepseek/deepseek-r1-distill-llama-70b microsoft/wizardlm-2-8x22b
amazon/nova-pro-v1 amazon/nova-lite-v1 perplexity/sonar
nousresearch/hermes-3-llama-3.1-70b""".split())
panel = sorted(model for model in p_ft if model in spread and r2.get(model, 1.0) >= 0.5)
old = [model for model in panel if model not in prospective]
new = [model for model in panel if model in prospective]

def fam(model):
    """Same lineage rule as family_robust.py: base lineage resolves before vendor."""
    v = model.split("/")[-1].lower()
    for key, f in (("llama", "llama"), ("qwen", "qwen"), ("mistral", "mistral"),
                   ("ministral", "mistral"), ("mixtral", "mistral"), ("codestral", "mistral"),
                   ("gpt", "openai"), ("o3", "openai"), ("claude", "anthropic"),
                   ("gemini", "google"), ("gemma", "google"), ("deepseek", "deepseek"),
                   ("grok", "xai"), ("nova", "amazon"), ("command", "cohere"),
                   ("phi", "microsoft"), ("wizardlm", "microsoft"), ("hermes", "nous"),
                   ("sonar", "perplexity")):
        if key in v:
            return f
    return v


# Twelve families in a single-column scatter is more categories than hue alone can carry, so the
# seven that hold three or more models get a colour-blind-safe hue each and the five singleton or
# pair families share one neutral. Saying "other (5 families)" is honest; twelve near-identical
# hues would only look like twelve.
# Meta, DeepSeek and Qwen are all blue-to-violet in their own branding, and in this panel colour
# is the ONLY discriminator (every marker is a circle), so all three cannot keep their true hue.
# DeepSeek keeps the primary blue, Meta takes the lighter sky end and Qwen the violet end.
FAM_COLOUR = {"deepseek": "#1D4ED8", "llama": "#0EA5E9", "qwen": "#9333EA",
              "google": "#34A853", "openai": "#0F766E", "mistral": "#FF7000",
              "anthropic": "#C1654A"}
OTHER = "#9AA3AD"
# The legend used the log's provider keys, so the family holding Claude read "anthropic" while
# every other figure in the paper says "Claude". Label families the way the prose does.
FAM_LABEL = {"llama": "Llama", "openai": "GPT", "qwen": "Qwen", "google": "Gemini/Gemma",
             "mistral": "Mistral", "anthropic": "Claude", "deepseek": "DeepSeek"}
counts = defaultdict(int)
for m in panel:
    counts[fam(m)] += 1

xs = np.array([p_ft[m] for m in panel])
ys = np.array([spread[m] for m in panel])
coef = np.polyfit(xs, ys, 1)
line_x = np.linspace(xs.min(), xs.max(), 100)
# One panel per family (reviewer request). Every panel repeats the whole panel in grey and the
# pooled OLS line, so a family is read against the same reference rather than its own fit.
order = [f for f in sorted(FAM_COLOUR, key=lambda k: -counts[k]) if counts[f]] + ["__other__"]
set_text_sizes(proceedings=True)
fig, axes = plt.subplots(3, 3, figsize=(3.3, 3.1), sharex=True, sharey=True)
for ax, f in zip(axes.ravel(), order):
    if f == "__other__":
        ms = [m for m in panel if fam(m) not in FAM_COLOUR]
        col, lab = NEUTRAL, "5 others"
    else:
        ms = [m for m in panel if fam(m) == f]
        col, lab = FAM_COLOUR[f], FAM_LABEL[f].replace("Gemini/Gemma", "Google")
    rest = [m for m in panel if m not in ms]
    ax.scatter([p_ft[m] for m in rest], [spread[m] for m in rest], s=5, c="#D3D7DC", linewidths=0, zorder=1)
    ax.plot(line_x, coef[0] * line_x + coef[1], color=INK, lw=LW_REF, alpha=0.7, zorder=2)
    fill = [m for m in ms if m not in prospective]
    holl = [m for m in ms if m in prospective]
    ax.scatter([p_ft[m] for m in fill], [spread[m] for m in fill], s=17, c=col, linewidths=0, zorder=3)
    ax.scatter([p_ft[m] for m in holl], [spread[m] for m in holl], s=17, facecolors="white",
               edgecolors=col, linewidths=1.0, zorder=4)
    ax.set_title("%s (%d)" % (lab, len(ms)), pad=2, fontsize=FS_TICK)
    ax.set_ylim(-4, 88); ax.set_xlim(xs.min() - 0.04, xs.max() + 0.04)
    ax.set_xticks([0, 0.4]); ax.set_yticks([0, 40, 80])
    style(ax)
# Ninth cell: the key. The panel above it loses its shared tick labels, so restore them.
key = axes.ravel()[-1]
key.axis("off")
axes[1, 2].tick_params(labelbottom=True)
key.legend(handles=[
    Line2D([], [], marker="o", ls="", color=INK, ms=4.6, mew=0, label="first round"),
    Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.0, ms=4.6, label="prospective"),
    Line2D([], [], marker="o", ls="", color="#D3D7DC", ms=3.0, mew=0, label="rest of panel"),
    Line2D([], [], color=INK, lw=LW_REF, alpha=0.7, label="pooled OLS")],
    loc="center right", bbox_to_anchor=(1.12, 0.42), handletextpad=0.3, handlelength=1.0,
    labelspacing=0.45, borderaxespad=0.0)
fig.text(0.54, 0.01, r"frame-matched group pull $p_{\mathrm{ft}}$", fontsize=FS_BASE, ha="center", va="bottom")
fig.text(0.01, 0.53, "final opinion spread", fontsize=FS_BASE, rotation=90, ha="left", va="center")
fig.tight_layout(rect=(0.06, 0.065, 1, 1), w_pad=0.5, h_pad=0.6)
fig.savefig(OUT / "fig8_panel.pdf")
plt.close(fig)

print("Wrote fig1..fig8 to", OUT)
