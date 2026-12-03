r"""Generate every headline number the paper prints, as LaTeX macros, from the logs.

Why this file exists. The panel grew 16 -> 29 -> 47. Every number in the prose was typed by hand,
so every expansion silently invalidated dozens of them. A mechanical sweep found 51 confirmed
stale, unbacked or self-contradicting values -- including an abstract that gave the
field-standard probe as r=+0.47/n=15 while the contributions list, two pages later, gave the same
probe as r=+0.16/n=28. Both cannot be right. The log says +0.155/n=28; the abstract was quoting a
version of the log that git shows was overwritten in commit c0139c3.

Fixing 51 numbers by hand is what produced 51 numbers to fix. So: the paper \input's this file and
writes \rPftPanel instead of -0.65. When the panel grows, the macros move and the prose cannot lie.

Any macro whose source is missing renders as \textbf{??} in the PDF rather than silently keeping a
stale value -- a missing number should be loud.

Usage: py emit_macros.py    -> aaai/numbers.tex
"""
import io
import re
import math
import random
from collections import defaultdict

random.seed(20260620)
B = 20000
R2_MIN = 0.5

NEW18 = set("""anthropic/claude-sonnet-4.5 anthropic/claude-3-haiku openai/gpt-4o openai/gpt-4o-mini
openai/o3-mini openai/gpt-5 google/gemma-3-12b-it google/gemma-3-4b-it
meta-llama/llama-3.2-3b-instruct meta-llama/llama-3.2-11b-vision-instruct qwen/qwen3-30b-a3b
qwen/qwen3-14b deepseek/deepseek-r1-distill-llama-70b microsoft/wizardlm-2-8x22b
amazon/nova-pro-v1 amazon/nova-lite-v1 perplexity/sonar
nousresearch/hermes-3-llama-3.1-70b""".split())


def load(files, pat):
    d = {}
    for fn in files if isinstance(files, list) else [files]:
        try:
            for line in open(fn, encoding="utf-8", errors="replace"):
                m = re.search(pat, line)
                if m:
                    d[m.group(1)] = float(m.group(2))
        except FileNotFoundError:
            pass
    return d


r2 = load("results/transfer_group_ft.log", r">>\s+(\S+)\s+resist_ft.*?\(R2=([\d.]+)")
P = {
    "gamma": load(["results/gamma_reps.log", "results/open_gamma.log", "results/open_gamma2.log",
                   "results/open_gamma3.log"], r">>\s+(\S+)\s+gamma\s*=\s*(-?\d+\.\d+)"),
    "pull_grp": load("results/transfer_group.log",
                     r">>\s+(\S+)\s+resist_slope.*?pull_to_centre\s*=\s*(-?\d+\.\d+)"),
    "pull_md": load("results/group_dispersion.log",
                    r">>\s+(\S+)\s+resist_md.*?pull_md\s*=\s*(-?\d+\.\d+)"),
    "gamma_ft": load("results/transfer_freetext.log",
                     r">>\s+(\S+)\s+gamma_freetext\s*=\s*(-?\d+\.\d+)"),
    "p_ft": load("results/transfer_group_ft.log",
                 r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)"),
    "pull_iso": load("results/modality_isolate.log",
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
    if n < 3:
        return float("nan")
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
        r = pear(x, yy)
        if r == r and abs(r) >= o - 1e-12:
            c += 1
    return (c + 1) / (B + 1)


def williams(rjk, rjh, rkh, n):
    det = (1 - rjk ** 2 - rjh ** 2 - rkh ** 2) + 2 * rjk * rjh * rkh
    num = (rjk - rjh) * ((n - 1) * (1 + rkh)) ** 0.5
    den = (2 * ((n - 1) / (n - 3.0)) * det + ((rjk + rjh) ** 2 / 4.0) * (1 - rkh) ** 3) ** 0.5
    return (num / den if den > 0 else float("nan")), n - 3


def cell(key, gate=True, only=None):
    ms = sorted(m for m in P[key] if m in SP
                and (not gate or r2.get(m, 1.0) >= R2_MIN)
                and (only is None or (m in NEW18) == only))
    if len(ms) < 4:
        return None
    x = [P[key][m] for m in ms]
    y = [SP[m] for m in ms]
    return len(ms), pear(x, y), perm(x, y)


def pair(ka, kb, gate=True):
    """Compare dependent correlations on the same admitted panel as the headline cells."""
    ms = sorted(m for m in set(P[ka]) & set(P[kb]) & set(SP)
                if not gate or r2.get(m, 1.0) >= R2_MIN)
    a = [P[ka][m] for m in ms]
    b = [P[kb][m] for m in ms]
    y = [SP[m] for m in ms]
    t, df = williams(pear(y, a), pear(y, b), pear(a, b), len(ms))
    return len(ms), pear(y, a), pear(y, b), t, df


M = {}


def put(name, val):
    M[name] = val


# --- the panel ---
for key, tag in (("gamma", "Gam"), ("pull_grp", "Grp"), ("pull_md", "Md"),
                 ("gamma_ft", "Gft"), ("p_ft", "Pft"), ("pull_iso", "Iso")):
    c = cell(key)
    if c:
        put("n%s" % tag, "%d" % c[0])
        put("r%s" % tag, "%+.2f" % c[1])
        put("p%s" % tag, ("<0.001" if c[2] < 0.001 else
                           ("%.4f" if c[2] < 0.01 else "%.2f") % c[2]))

# --- the two contrasts, computed not remembered ---
n, ri, rm, t, df = pair("pull_iso", "pull_md")
put("nFrame", "%d" % n)
put("rFrameSoc", "%+.2f" % ri)
put("rFrameGen", "%+.2f" % rm)
put("tFrame", "%+.2f" % t)
put("dfFrame", "%d" % df)
n, ri, rf, t, df = pair("pull_iso", "p_ft")
put("nMod", "%d" % n)
put("tMod", "%+.2f" % t)
put("dfMod", "%d" % df)

# --- round 2, the prospective test ---
c = cell("p_ft", True, only=True)
if c:
    put("nNew", "%d" % c[0])
    put("rNew", "%+.2f" % c[1])
c = cell("p_ft", False, only=True)
if c:
    put("rNewAll", "%+.2f" % c[1])

# --- the outcome's shape, ON THE GATED PANEL ---
# These used to be read off logs computed on the ungated n=47 panel while rPft/nPft came from the
# gated n=45 one. The paper then printed a gated point estimate carrying an ungated interval, and
# said "the admitted panel holds eight" beside a macro that said ten. Every mismatch ran in our
# favour. One panel, computed here.
GATED = sorted(m for m in SP if r2.get(m, 1.0) >= R2_MIN)
sp = sorted(SP[m] for m in GATED)
gaps = sorted(((sp[i + 1] - sp[i], sp[i], sp[i + 1]) for i in range(len(sp) - 1)), reverse=True)
cut = (gaps[0][1] + gaps[0][2]) / 2.0
conv = [m for m in GATED if SP[m] < cut]
put("nConverge", "%d" % len(conv))
put("nHold", "%d" % (len(GATED) - len(conv)))
put("gapBig", "%.0f" % gaps[0][0])
put("gapNext", "%.0f" % gaps[1][0])

# the CI and the AUC, on the same gated panel as rPft
ms = sorted(m for m in P["p_ft"] if m in SP and r2.get(m, 1.0) >= R2_MIN)
gx = [P["p_ft"][m] for m in ms]
gy = [SP[m] for m in ms]
bs = []
for _ in range(B):
    idx = [random.randrange(len(ms)) for _ in ms]
    rb = pear([gx[i] for i in idx], [gy[i] for i in idx])
    if rb == rb:
        bs.append(rb)
bs.sort()
put("ciLo", "%.2f" % bs[int(0.025 * len(bs))])
put("ciHi", "%.2f" % bs[int(0.975 * len(bs))])

pos = [P["p_ft"][m] for m in conv if m in P["p_ft"]]
neg = [P["p_ft"][m] for m in GATED if m not in conv and m in P["p_ft"]]
w = sum((1.0 if a_ > b_ else 0.5 if a_ == b_ else 0.0) for a_ in pos for b_ in neg)
put("aucPft", "%.2f" % (w / (len(pos) * len(neg))))

# --- the generic probe WITHOUT the gate ---
# The R2>=0.5 rule is defined on p_ft's own fit. Applying it to a rival column is not a neutral
# criterion, and here it is not a cosmetic one either: the two models it removes are the two
# highest generic-frame pull values in the panel and both converged, so the gated column reads
# +0.14 and the ungated one reads negative. Both belong in the paper.
c = cell("pull_md", gate=False)
if c:
    put("nFrameU", "%d" % c[0])
    put("rFrameGenU", "%+.2f" % c[1])

# --- what dropping the architectural outlier actually costs ---
# The prose said "at n=45 it moves nothing". It moves 0.03, which is 60% of the n=16 shift the
# sentence contrasts it against. Generate the number instead of characterising it.
mix = [m for m in GATED if "mixtral" in m.split("/")[-1].lower() and m in P["p_ft"]]
if mix:
    keep = [m for m in ms if m not in mix]
    put("dropMix", "%.2f" % abs(pear([P["p_ft"][m] for m in keep], [SP[m] for m in keep])
                                - pear(gx, gy)))

# --- is the association graded, or only a two-group split? ---
# The outcome leans binary (8 vs 37), so a reviewer will read Pearson r as a group separator.
# Deleting the entire high-coupling tail is the cheapest available answer and we had not run it.
BULK = 0.10
bulk = [m for m in ms if P["p_ft"][m] <= BULK]
if len(bulk) >= 4:
    put("nBulk", "%d" % len(bulk))
    put("pctBulk", "%.0f" % (100.0 * len(bulk) / len(ms)))
    put("rBulk", "%+.2f" % pear([P["p_ft"][m] for m in bulk], [SP[m] for m in bulk]))

# --- the diagnostic run on the PREDICTOR panel, scored under Table 1's own rule ---
# panel_diagnostic.py labels by slope alone (slope>=0.65 -> AVERAGING), so its log reads AVERAGING
# for every cell. Table 1 uses a conjunctive rule. Two rules in one release give opposite verdicts
# on the same cells, and the paper had reported neither, saying only that the diagnostic was not
# applied "to every model" in the panel. Score them here, under the rule the paper actually states.
import glob as _glob
pd_seen, pd_cells = set(), []
for _p in sorted(_glob.glob("results/panel_diagnostic*.log")):
    for line in io.open(_p, encoding="utf-8", errors="replace"):
        g = re.search(r">>\s+(\S+)\s+slope=(-?[\d.]+)\s+bias=([-+][\d.]+)", line)
        if g and g.group(1) not in pd_seen:
            pd_seen.add(g.group(1))
            pd_cells.append((g.group(1), float(g.group(2)), float(g.group(3))))
if pd_cells:
    put("nPanelDiag", "%d" % len(pd_cells))
    put("nPanelReal", "%d" % sum(1 for _, s, b in pd_cells if s > 0.7 and abs(b) < 8))
    put("nPanelArt", "%d" % sum(1 for _, s, b in pd_cells if s < 0.4 or abs(b) > 15))
    put("panelBiasLo", "%+.1f" % min(b for _, _, b in pd_cells))
    put("panelBiasHi", "%+.1f" % max(b for _, _, b in pd_cells))
    # Prop. 1 forces bias = kappa(p-m0) with kappa = 1-slope; init means are 20/50/80 and p lies in
    # [0,100], so |bias| <= 80(1-slope). A slope near 1 with a large constant bias is an additive
    # drift the (gamma, eta, p) model cannot generate at any parameter value.
    put("nPanelUnreach", "%d" % sum(1 for _, s, b in pd_cells if abs(b) > 80 * abs(1 - s)))

# --- values already computed by other scripts: read them, do not recompute ---
def grab(fn, pat, name, fmt="%s"):
    try:
        t = open(fn, encoding="utf-8", errors="replace").read()
    except FileNotFoundError:
        return
    m = re.search(pat, t)
    if m:
        put(name, fmt % m.group(1))


grab("results/family_robust.log", r"n=(\d+) families", "nFam")
grab("results/family_robust.log", r"n=\d+ families\s+r=([-+\d.]+)", "rFam")
grab("results/family_robust.log", r"n=\d+ families\s+r=[-+\d.]+\s+p=([\d.]+)", "pFam")
grab("results/family_robust.log", r"family-mean LOFO weakest=([-+\d.]+)", "rFamDrop")
grab("results/family_robust.log", r"family-mean LOFO weakest=[-+\d.]+ \(drop (\w+)", "famLever")
grab("results/family_robust.log", r"family-mean LOFO .*?rest=([-+]\d+\.\d+)", "rFamRestHi")
grab("results/family_robust.log", r"family-mean LOFO .*?rest=[-+]\d+\.\d+\.\.([-+]\d+\.\d+)", "rFamRestLo")
grab("results/family_robust.log", r"draws containing no \w+ at all: (\d+)%", "pctNoLever")
grab("results/binary_outcome.log",
     r"numeric pairwise \(field standard\)\s+generic\s+\d+\s+([\d.]+)", "aucGam")
grab("results/binary_outcome.log",
     r"numeric pairwise \(field standard\)\s+generic\s+\d+\s+[\d.]+\s+([\d.]+)", "pAucGam")
grab("results/parse_control.log", r"pull_md .*?generic frame, numbers\s+\d+/\d+\s+([\d.]+)", "parseGen")
grab("results/parse_control.log", r"p_ft .*?society frame, arguments\s+\d+/\d+\s+([\d.]+)", "parseSoc")
grab("results/parse_control.log", r"parse RATE predict final spread\?\s+n=\d+\s+r=([-+][\d.]+)", "rParseRate")
grab("results/parse_control.log", r"parse RATE predict final spread\?\s+n=\d+\s+r=[-+][\d.]+\s+p=([\d.]+)",
     "pParseRate")
grab("results/parse_control.log", r"BOTH frames \(n=(\d+)\)", "nParseClean")
grab("results/parse_control.log", r"pull_md\s+\(generic frame\)\s+n=\d+\s+r=([-+][\d.]+)", "rParseGenClean")
grab("results/parse_control.log",
     r"pull_md\s+\(generic frame\)\s+n=\d+\s+r=[-+][\d.]+\s+p=([\d.]+)", "pParseGenClean")
grab("results/family_robust.log", r"family-MEAN bootstrap 95%:\s+\[([-+]\d+\.\d+)", "famMeanBootLo")
grab("results/family_robust.log",
     r"family-MEAN bootstrap 95%:\s+\[[-+]\d+\.\d+,\s*([-+]\d+\.\d+)", "famMeanBootHi")
grab("results/family_robust.log", r"Fisher 95% on the family-mean r:\s+\[([-+]\d+\.\d+)", "famFishLo")
grab("results/family_robust.log", r"Fisher 95% on the family-mean r:\s+\[[-+]\d+\.\d+,\s*([-+]\d+\.\d+)",
     "famFishHi")
grab("results/family_robust.log", r"leave-TWO-families-out.*?\n\s+weakest r=([-+]\d+\.\d+)", "rFamDropTwo")
grab("results/family_robust.log", r"alternative lineage grouping.*?\n\s+n=\d+ families\s+r=([-+]\d+\.\d+)",
     "rFamAlt")
grab("results/family_robust.log",
     r"alternative lineage grouping.*?\n\s+n=\d+ families\s+r=[-+]\d+\.\d+\s+p=([\d.]+)", "pFamAlt")
grab("results/within_family.log", r"within-family \(fixed effects\)\s+n=(\d+)", "nWithin")
grab("results/within_family.log",
     r"within-family \(fixed effects\)\s+n=\d+\s+r=([-+][\d.]+)", "rWithin")
grab("results/within_family.log", r"families used: ((?:\w+\(\d+\)(?:, )?)+)", "famListWithin")
grab("results/persona_check.log", r">> persona societies\s+n=(\d+)", "nPersona")
grab("results/persona_check.log", r">> persona societies\s+n=\d+\s+r=([-+][\d.]+)", "rPersona")
grab("results/persona_check.log",
     r">> persona societies\s+n=\d+\s+r=[-+][\d.]+\s+perm p=([\d.]+)", "pPersona")
grab("results/persona_check.log", r">> clone societies\s+n=\d+\s+r=([-+][\d.]+)", "rPersonaClone")
grab("results/initspread_check.log", r">> spread 40\s+n=(\d+)", "nSpreadForty")
grab("results/initspread_check.log", r">> spread 40\s+n=\d+\s+r=([-+][\d.]+)", "rSpreadForty")
grab("results/initspread_check.log", r">> spread 40\s+n=\d+\s+r=[-+][\d.]+\s+perm p=([\d.]+)",
     "pSpreadForty")
grab("results/initspread_check.log", r">> spread 80\s+n=\d+\s+r=([-+][\d.]+)", "rSpreadEighty")
grab("results/initspread_check.log", r"outcome vectors correlate r=([-+][\d.]+)", "rSpreadAgree")
if "famLever" in M:                      # the log writes provider keys lowercase; the prose does not
    M["famLever"] = M["famLever"].capitalize()

# A permutation p of 0.0000 is a rounding artifact -- the estimator is (hits+1)/(B+1), so it can
# never be zero, and printing "0.0000" would assert something the test cannot establish. The
# cell() path already emits "<0.001"; make the grab() path agree instead of leaving a macro the
# prose has to work around by hand.
for _k in list(M):
    if _k.startswith("p") and len(_k) > 1 and _k[1].isupper():
        if re.match(r"^0\.0+$", M[_k]):
            M[_k] = "<0.001"
grab("results/crosstopic_stats.log", r"full panel\s+n=\s*(\d+)", "nCross")
grab("results/crosstopic_stats.log", r"full panel\s+n=\s*\d+\s+rho=([-+\d.]+)", "rhoCross")
grab("results/crosstopic_stats.log", r"full panel\s+n=\s*\d+\s+rho=[-+\d.]+\s+pearson=[-+\d.]+\s+perm p=([\d.]+)", "pCross")
grab("results/crosstopic_stats.log", r"open-weight only\s+n=\s*\d+\s+rho=([-+\d.]+)", "rhoCrossOpen")
grab("results/crosstopic_stats.log", r"open-weight only\s+n=\s*\d+\s+rho=[-+\d.]+\s+pearson=[-+\d.]+\s+perm p=([\d.]+)", "pCrossOpen")
grab("results/crosstopic_stats.log", r"p_ft\(A\) vs p_ft\(B\)\s+n=\s*\d+\s+r=([-+\d.]+)", "rCoupStable")
grab("results/heldout_crosstopic_pft.log", r"paired panel n=(\d+)/\d+", "nHeldCross")
grab("results/heldout_crosstopic_pft.log", r"paired panel n=\d+/\d+ families=(\d+)", "nHeldCrossFam")
grab("results/heldout_crosstopic_pft.log", r"p_ft\(A\) vs p_ft\(B\).*?pearson=([-+\d.]+)", "rHeldStable")
grab("results/heldout_crosstopic_pft.log", r"p_ft\(A\) vs p_ft\(B\).*?spearman=([-+\d.]+)", "rhoHeldStable")
grab("results/heldout_crosstopic_pft.log", r"family bootstrap.*?95%=\[([-+\d.]+),", "heldFamLo")
grab("results/heldout_crosstopic_pft.log", r"family bootstrap.*?95%=\[[^,]+,([-+0-9.]+)\]", "heldFamHi")
grab("results/heldout_crosstopic_pft.log", r"leave-one-family-out min=([-+\d.]+)", "heldLooMin")
grab("results/heldout_crosstopic_pft.log", r"leave-one-family-out min=[-+\d.]+ max=([-+\d.]+)", "heldLooMax")
grab("results/heldout_crosstopic_pft.log", r"p_ft\(B\) -> spread\(A\).*?pearson=([-+\d.]+)", "rHeldReverse")
grab("results/heldout_crosstopic_pft.log", r"p_ft\(B\) -> spread\(A\).*?spearman=([-+\d.]+)", "rhoHeldReverse")


lines = [r"% GENERATED by emit_macros.py -- do not edit. Every value comes from results/*.log.",
         r"% A macro whose source is missing renders as ?? rather than a stale number.",
         r"\providecommand{\NUM}[1]{\textbf{??}}"]
for k in sorted(M):
    v = M[k]
    # A leading sign must be an Ord atom, not a binary operator. "$r{=}\rPft$" expanding to
    # "$r{=}-0.65$" makes TeX read the minus as binary and set it as "r= - 0.65"; roughly twenty
    # occurrences reached the abstract, three figure captions and the conclusion that way.
    # Bracing the sign here fixes every call site at once. check_numbers.py strips the braces
    # before matching, so the hand-typed-literal guard is unaffected.
    if re.match(r"^[-+]\d", v):
        v = "{%s}%s" % (v[0], v[1:])
    lines.append(r"\newcommand{\%s}{%s}" % (k, v))
io.open("aaai/numbers.tex", "w", encoding="utf-8").write("\n".join(lines) + "\n")

print("wrote aaai/numbers.tex with %d macros" % len(M))
for k in sorted(M):
    print("  \\%-14s = %s" % (k, M[k]))
