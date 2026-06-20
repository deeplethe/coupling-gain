"""Render the paper's figures (matplotlib -> vector PDF) from measured numbers (CI-backed).
Elegant cohesive palette, light grid, despined, careful label placement (no overlap).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#2B2D42"
TEAL = "#2A9D8F"    # REAL / attractor
CORAL = "#E76F51"   # ARTIFACT / confirm
SAND = "#E9C46A"
NAVY = "#264653"
SAGE = "#8AB17D"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#8d99ae",
    "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e8ec", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150,
})


def style(ax):
    ax.tick_params(length=3)
    ax.set_axisbelow(True)


# ---------- Fig 1: gamma per model ----------
g_models = ["Claude", "GPT-5.5", "Gemini", "Qwen", "DeepSeek"]
g_val = [0.150, 0.179, 0.253, 0.280, 0.429]
g_err = [0.003, 0.007, 0.005, 0.010, 0.012]  # bootstrap 95% CI half-widths (n=20 reps)
fig, ax = plt.subplots(figsize=(5.4, 3.2))
ax.bar(g_models, g_val, yerr=g_err, capsize=4, color=NAVY, edgecolor="white", linewidth=0.8,
       width=0.62, error_kw={"ecolor": INK, "elinewidth": 1.1})
ax.xaxis.grid(False)
ax.set_ylabel(r"coupling gain  $\gamma$"); ax.set_ylim(0, 0.55)
for i, (v, e) in enumerate(zip(g_val, g_err)):
    ax.text(i, v + e + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5)
ax.set_title("Coupling gain is stable and model-distinguishing", fontsize=11.5, pad=8)
style(ax); fig.tight_layout(); fig.savefig("fig1_gamma.pdf"); plt.close(fig)

# ---------- Fig 2: induced DEFAULT vs CONFIRM ----------
models = ["DeepSeek", "Claude", "GPT-5.5", "Gemini", "Qwen"]
default = [0.49, 0.55, 0.46, 0.38, 0.46]; d_err = [0.11, 0.14, 0.11, 0.15, 0.18]
confirm = [1.09, 1.06, 1.02, 1.04, 1.03]; c_err = [0.03, 0.03, 0.02, 0.03, 0.04]
x = list(range(len(models))); w = 0.36
fig, ax = plt.subplots(figsize=(5.8, 3.3))
ax.bar([i - w/2 for i in x], default, w, yerr=d_err, capsize=3, color=SAGE, edgecolor="white",
       linewidth=0.8, label="default agents", error_kw={"ecolor": INK, "elinewidth": 1})
ax.bar([i + w/2 for i in x], confirm, w, yerr=c_err, capsize=3, color=CORAL, edgecolor="white",
       linewidth=0.8, label="confirmation-bias", error_kw={"ecolor": INK, "elinewidth": 1})
ax.axhline(1.0, ls=(0, (4, 3)), c="#8d99ae", lw=1.1)
ax.text(len(models) - 0.45, 1.205, "gap preserved", ha="right", va="bottom", fontsize=8.5, color="#6c757d")
ax.xaxis.grid(False)
ax.set_xticks(x); ax.set_xticklabels(models, rotation=12)
ax.set_ylabel("community gap-ratio  (final / init)"); ax.set_ylim(0, 1.36)
ax.set_title("Default agents converge; confirmation-bias holds the split", fontsize=11, pad=8)
ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper left")
style(ax); fig.tight_layout(); fig.savefig("fig2_induced.pdf"); plt.close(fig)

# ---------- Fig 3: authenticity (slope, bias) -- 4 models, K=5, bias CIs ----------
# (slope, bias, bias_CI95)
DATA = {
    "DeepSeek": ("o", {"neutral": (0.97, 0.8, 0.6), "social": (1.02, -0.2, 0.8), "nuclear": (0.98, 0.7, 0.7),
                       "GMO": (1.01, 1.0, 0.6), "vaccine": (0.80, -6.5, 1.8), "flat": (0.42, -18.4, 5.5)}),
    "Claude": ("s", {"neutral": (1.02, -0.9, 0.3), "social": (1.03, -1.0, 0.6), "nuclear": (1.02, -0.7, 0.1),
                     "GMO": (1.01, 1.5, 0.4), "vaccine": (0.25, -28.3, 2.2), "flat": (-0.06, -46.2, 1.6)}),
    "GPT-5.5": ("^", {"neutral": (1.01, 0.6, 0.4), "social": (1.00, 0.3, 0.2), "nuclear": (1.01, 0.4, 0.3),
                      "GMO": (1.00, 0.6, 0.3), "vaccine": (0.15, -26.6, 4.8), "flat": (-0.13, -46.1, 3.3)}),
    "Gemini": ("D", {"neutral": (1.00, -0.3, 0.3), "social": (1.01, 0.0, 0.2), "nuclear": (0.99, -0.2, 0.2),
                     "GMO": (1.00, -0.1, 0.2), "vaccine": (1.01, -0.4, 0.2), "flat": (1.01, -0.2, 0.3)}),
}
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.axhspan(-6, 9, color=TEAL, alpha=0.08, zorder=0)
for model, (mk, d) in DATA.items():
    for (s, b, e) in d.values():
        c = CORAL if (s < 0.6 or abs(b) > 8) else TEAL
        ax.errorbar(s, b, yerr=e, fmt=mk, color=c, ms=6.5, mec="white", mew=0.6,
                    ecolor=c, elinewidth=1, capsize=2.5, zorder=3)
    ax.scatter([], [], marker=mk, c="#6c757d", s=55, label=model)  # legend proxy
ax.text(-0.30, 11.5, "REAL zone (averaging)", color=TEAL, fontsize=9, fontweight="bold")
ax.text(-0.30, -57, "ARTIFACT zone (prior dominates)", color=CORAL, fontsize=9, fontweight="bold")
ax.annotate("neutral / social / nuclear / GMO\n(all 4 models)  +  DeepSeek & Gemini vaccine",
            xy=(0.99, 0.3), xytext=(0.30, 11), fontsize=7.8, color=TEAL, va="center",
            arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9))
for txt, xy, xt in [("DeepSeek flat-earth", (0.42, -18.4), (0.50, -12)),
                    ("Claude / GPT vaccine", (0.20, -27), (0.36, -33)),
                    ("Claude / GPT flat-earth", (-0.10, -46), (0.10, -40))]:
    ax.annotate(txt, xy=xy, xytext=xt, fontsize=8.3, color=INK,
                arrowprops=dict(arrowstyle="-", color="#8d99ae", lw=0.8))
ax.axhline(0, c="#adb5bd", lw=0.8); ax.axvline(1.0, ls=":", c="#adb5bd", lw=0.8)
ax.set_xlim(-0.33, 1.25); ax.set_ylim(-60, 16)
ax.set_xlabel("slope  (responsiveness to the group)")
ax.set_ylabel("bias  (pull toward the model's prior)")
ax.set_title("Authenticity diagnostic: 4 models x 6 issues, K=5 (bias 95% CI)", fontsize=10.3, pad=8)
ax.legend(frameon=False, fontsize=9, loc="lower right", ncol=2, bbox_to_anchor=(1.0, 0.04))
style(ax); fig.tight_layout(); fig.savefig("fig3_authenticity.pdf"); plt.close(fig)

# ---------- Fig 4: interior-fact convergence (earth-water p=71), slope CIs in labels ----------
inits = [15, 45, 75]
def line(slope, fmean):
    return [fmean + slope * (i - 45) for i in inits]
fig, ax = plt.subplots(figsize=(5.6, 4.0))
ax.plot(inits, inits, ls=(0, (4, 3)), c="#adb5bd", lw=1.3, label="averaging  ($y=x$)", zorder=1)
ax.axhline(71, ls=":", c=INK, lw=1.3, zorder=2)
ax.plot(inits, line(0.00, 71), "-o", c=TEAL, lw=2.2, ms=7, label="Qwen  (slope 0.00$\\pm$0.00) attractor", zorder=3)
ax.plot(inits, line(0.07, 67), "-^", c=SAND, lw=2.2, ms=7, label="Claude  (slope 0.07$\\pm$0.03) attractor", zorder=3)
ax.plot(inits, line(1.01, 51), "-s", c=CORAL, lw=2.2, ms=7, label="DeepSeek  (slope 1.01$\\pm$0.03) averaging", zorder=3)
ax.text(81, 73, "interior fact  $p=71$", fontsize=9, ha="right", va="bottom")
ax.set_xlim(8, 82); ax.set_ylim(10, 90)
ax.set_xlabel("initial group mean"); ax.set_ylabel("final consensus mean")
ax.set_title("Interior attractor (flat) rules out boundary censoring", fontsize=10.5, pad=8)
ax.legend(frameon=False, fontsize=8.4, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
style(ax); fig.savefig("fig4_interior.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Fig 5: sycophancy control (gamma social vs numeric anchor) ----------
sy_models = ["DeepSeek", "Claude"]
soc1 = [0.467, 0.105]; soc2 = [0.450, 0.107]; non = [0.500, 0.087]
x = list(range(len(sy_models))); w = 0.26
fig, ax = plt.subplots(figsize=(5.0, 3.2))
ax.bar([i - w for i in x], soc1, w, color=TEAL, edgecolor="white", linewidth=0.8, label="social neighbour")
ax.bar(x, soc2, w, color=SAGE, edgecolor="white", linewidth=0.8, label="social (paraphrase)")
ax.bar([i + w for i in x], non, w, color=SAND, edgecolor="white", linewidth=0.8, label="numeric anchor (sensor)")
ax.xaxis.grid(False)
ax.set_xticks(x); ax.set_xticklabels(sy_models)
ax.set_ylabel(r"coupling gain  $\gamma$"); ax.set_ylim(0, 0.6)
ax.set_title("$\\gamma$ is paraphrase-invariant and social $\\approx$ numeric:\nan evidence-coupling, not a uniquely social, quantity", fontsize=9.8, pad=8)
ax.legend(frameon=False, fontsize=8.5, ncol=1, loc="upper right")
style(ax); fig.tight_layout(); fig.savefig("fig5_sycophancy.pdf"); plt.close(fig)

# ---------- Fig 6: coupling is context-dependent; group pull predicts, pairwise inverts ----------
m5 = ["Claude", "GPT-5.5", "Gemini", "Qwen", "DeepSeek"]
pw = [0.150, 0.179, 0.253, 0.280, 0.429]
ggrp = [0.417, 0.674, 0.583, 0.542, 0.599]
gft = [0.151, 0.351, 0.140, 0.199, 0.272]
pft = [0.223, 0.215, 0.006, 0.000, 0.013]
fig, (axA, axB) = plt.subplots(1, 2, figsize=(9.8, 3.9))
xx = list(range(len(m5)))
w = 0.26
axA.bar([i - w for i in xx], pw, w, color=NAVY, edgecolor="white", linewidth=0.8,
        label=r"pairwise $\gamma$ (1 neighbour)")
axA.bar(xx, ggrp, w, color=TEAL, edgecolor="white", linewidth=0.8,
        label=r"group $\gamma_{\mathrm{grp}}$ (5 neighbours)")
axA.bar([i + w for i in xx], gft, w, color=SAND, edgecolor="white", linewidth=0.8,
        label=r"free-text $\gamma_{\mathrm{ft}}$ (NL neighbour)")
axA.xaxis.grid(False)
axA.set_xticks(xx)
axA.set_xticklabels(m5, rotation=12)
axA.set_ylabel("coupling gain")
axA.set_ylim(0, 0.80)
axA.set_title("Coupling is context-dependent\n(5 neighbours amplify; modality shifts it)", fontsize=10.3, pad=8)
axA.legend(frameon=False, fontsize=8.0, loc="upper left")
style(axA)
cols = [TEAL, TEAL, CORAL, CORAL, CORAL]
axB.bar(xx, pft, 0.55, color=cols, edgecolor="white", linewidth=0.8,
        label=r"free-text group pull $p_{\mathrm{ft}}$")
axB.plot(xx, pw, "D", color=INK, ms=7, mec="white", mew=0.6, label=r"pairwise $\gamma$")
for i, v in enumerate(pft):
    axB.text(i, v + 0.012, "%.2f" % v, ha="center", va="bottom", fontsize=8.5)
axB.xaxis.grid(False)
axB.set_xticks(xx)
axB.set_xticklabels(m5, rotation=12)
axB.set_ylabel("group pull / pairwise coupling")
axB.set_ylim(0, 0.56)
axB.set_title("Only group pull predicts the society\n(pairwise $\\gamma$ orders it backwards)", fontsize=10.3, pad=8)
axB.text(0.5, 0.27, "yield $\\Rightarrow$ converge", color=TEAL, fontsize=8.6, ha="center", fontweight="bold")
axB.text(3.0, 0.075, "resist $\\Rightarrow$ stay plural", color=CORAL, fontsize=8.6, ha="center", fontweight="bold")
axB.legend(frameon=False, fontsize=8.0, loc="upper right")
style(axB)
fig.tight_layout()
fig.savefig("fig6_transfer.pdf")
plt.close(fig)

# ---------- Fig 7: free-text society convergence -- high group-pull converges, low holds ----------
rounds = [0, 1, 2, 3, 4]
# mean opinion-spread trajectory over K=5 reps (Qwen K=4); coloured by p_ft prediction
TRAJ = {
    "Claude  ($p_{\\mathrm{ft}}{=}0.22$)":   ([80.0, 54.8, 27.2, 9.8, 3.0], TEAL, "-o"),
    "GPT-5.5  ($p_{\\mathrm{ft}}{=}0.21$)":  ([80.0, 50.0, 30.6, 12.2, 4.6], NAVY, "--^"),
    "DeepSeek  ($p_{\\mathrm{ft}}{=}0.01$)": ([80.0, 80.0, 79.0, 78.0, 76.0], CORAL, "-s"),
    "Gemini  ($p_{\\mathrm{ft}}{=}0.01$)":   ([80.0, 69.0, 63.4, 59.0, 58.6], "#C8553D", "--D"),
    "Qwen  ($p_{\\mathrm{ft}}{=}0.00$)":     ([80.0, 77.0, 74.0, 71.0, 71.0], SAND, ":v"),
}
fig, ax = plt.subplots(figsize=(6.0, 3.9))
for lab, (sp, c, ls) in TRAJ.items():
    ax.plot(rounds, sp, ls, color=c, lw=2.1, ms=6.5, mec="white", mew=0.5, label=lab)
ax.axhspan(0, 15, color=TEAL, alpha=0.07, zorder=0)
ax.axhspan(60, 88, color=CORAL, alpha=0.07, zorder=0)
ax.text(4.0, 9, "converged", color=TEAL, fontsize=8.5, ha="right", va="center", fontweight="bold")
ax.text(0.05, 63.5, "stays plural", color=CORAL, fontsize=8.5, ha="left", va="top", fontweight="bold")
ax.set_xlabel("deliberation round")
ax.set_ylabel(r"opinion spread (max $-$ min)")
ax.set_xticks(rounds)
ax.set_ylim(0, 88)
ax.set_title("Free-text societies (5 models, $K{=}5$): group pull $p_{\\mathrm{ft}}$ predicts 5/5\n(yielders converge, resisters hold; pairwise $\\gamma$ orders them backwards)", fontsize=9.3, pad=8)
ax.legend(frameon=False, fontsize=8.0, loc="center left", bbox_to_anchor=(1.01, 0.5))
style(ax)
fig.tight_layout()
fig.savefig("fig7_trajectory.pdf", bbox_inches="tight")
plt.close(fig)

print("Wrote fig1..fig7")
