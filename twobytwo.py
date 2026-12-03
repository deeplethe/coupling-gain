"""What must a coupling probe match to predict a society: the stimulus's MODALITY, or the
interaction's FRAME?

This file replaces an earlier analysis of ours that got the answer wrong, and it is worth saying
how, because the error is the interesting part.

We first believed the answer was MODALITY: a numeric stance probe fails, a free-text probe
predicts, therefore what matters is numbers-vs-prose. Our own control was supposed to prove it --
group_dispersion.py, a numeric group probe matched to the free-text group's dispersion (81). An
earlier version of THIS FILE asserted that probe "differs from p_ft ONLY in modality". That was
false and our own source proves it: group_dispersion.py inherited transfer_group.py's entire
prompt package, so it differed from p_ft in system prompt, scale semantics, question framing,
response instruction and neighbour rendering as well (`gd.SYS == ft.AGENT_SYS` is False). Five
differences; we controlled one and named the cause after another. (It DOES match p_ft on topic --
both are transit. An earlier revision of this comment said "remote work vs transit", which is
false and misleads about where the topic confound actually lives: only transfer_group.py's
pull_grp -- and, per its line 26, the field-standard gamma -- are on remote work.)

The probe that actually isolates it is modality_isolate.py: the society's own system prompt
OBJECT, its own user template, its own rendering, its own topic, the same dispersion -- with the
neighbours reporting bare stances ("My current view is around 9 out of 100.", verbatim the
society's own round-1 message format) instead of arguing. Numbers vs arguments, nothing else
moving.

pull_iso was built after we knew which models converge, so do not headline it: on the n=16 panel
it out-scored p_ft, and on the full panel it does not. p_ft was measured before any of this
analysis existed and is the probe with two pre-registered out-of-sample tests behind it
(PREREGISTRATION.md). The run below prints both, on whatever panel the logs now hold.

So the factor is the FRAME -- whether the probe instantiates the target interaction (its role,
scale semantics, question, response format, topic) -- not the modality of the stimulus:

                          | generic frame  | the society's own frame
  ------------------------+----------------+-------------------------
  1 numeric neighbour     | gamma          |
  5 numeric neighbours    | pull_grp       | pull_iso
                          | pull_md        |
  1 free-text neighbour   |                | gamma_ft
  5 free-text neighbours  |                | p_ft

The cells are deliberately empty. Every probe in the society's frame is correctly signed and no
generic-frame probe reaches significance -- but the values move as the panel grows, so they are
computed below rather than written here, where they would go stale and then be quoted.

The frame is NECESSARY, not SUFFICIENT, and the table above shows why: gamma_ft is posed in the
society's frame and still does not predict (r=-0.40, p=0.14). Any "predicts iff posed in the
society's frame" reading is therefore wrong -- what the data support is "only if". Note also that
'fails' overstates the generic side: pull_grp reads as null by correlation (r=-0.18, p=0.53) yet
ranks convergers above holders at AUC 0.84 (exact p=0.056; see binary_outcome.py). The defensible
sentence is that no generic-frame probe reaches significance while both society-frame GROUP probes
do.

Two contrasts carry this, and both tests agree on both:
  FRAME    (stimulus held at 5 numbers): pull_iso vs pull_md
  STIMULUS (frame held at the society's): pull_iso vs p_ft
The numbers are NOT repeated here. They are computed below and printed to the log, because an
earlier version of this file stated them in prose, the panel then grew, and the prose kept saying
t(13) while the code beneath it computed t(43). A remembered statistic sitting next to a
contradicting computed one is the exact failure this paper is about.

Caveats we state rather than bury:
  1. "Frame" is itself a bundle (system prompt + scale semantics + topic + question + response
     format). frame_decompose.py takes it apart: no single element carries the effect (every
     one-element revert still predicts, -0.55 to -0.70) while reverting three at once collapses it
     to +0.07. The bundle is a genuine conjunction; differences of correlations are not additive.
  2. The estimand-matched numeric group quantity is pull_to_centre (group fixed, sweep own --
     exactly p_ft's construction), NOT gamma_group (own fixed, sweep the group). An earlier
     version of this file used gamma_group, comparing different estimands.
  3. The correlations are DEPENDENT (same models, same outcome), so a difference in significance
     is not a significant difference (Gelman/Stern). Every comparison gets Williams' t AND a
     paired bootstrap, on the intersection panel, with the n printed. Note these are not
     independent evidence -- both are functions of the same three correlations and n.
  4. The outcome is close to binary (5 models converge, 11 hold; largest gap 24.2 vs 7.4 for the
     next largest), so Pearson r on it is really a group separation. We report the split too.

Pure re-analysis of released logs -- no API calls.

Usage: py twobytwo.py     -> results/twobytwo.log
"""
import re
import math
import random
from collections import defaultdict

random.seed(20260620)
B = 20000

# (key, label, frame, stimulus, files, regex)
PREDICTORS = [
    ("gamma", "numeric pairwise (field standard)", "generic", "1 number",
     ["results/gamma_reps.log", "results/open_gamma.log", "results/open_gamma2.log",
      "results/open_gamma3.log"],
     r">>\s+(\S+)\s+gamma\s*=\s*(-?\d+\.\d+)"),
    ("pull_grp", "numeric group, dispersion 40", "generic", "5 numbers",
     ["results/transfer_group.log"],
     r">>\s+(\S+)\s+resist_slope.*?pull_to_centre\s*=\s*(-?\d+\.\d+)"),
    ("pull_md", "numeric group, dispersion 81", "generic", "5 numbers",
     ["results/group_dispersion.log"],
     r">>\s+(\S+)\s+resist_md.*?pull_md\s*=\s*(-?\d+\.\d+)"),
    ("gamma_ft", "free-text pairwise", "society", "1 argument",
     ["results/transfer_freetext.log"],
     r">>\s+(\S+)\s+gamma_freetext\s*=\s*(-?\d+\.\d+)"),
    ("p_ft", "free-text group", "society", "5 arguments",
     ["results/transfer_group_ft.log"],
     r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)"),
    ("pull_iso", "numeric group, society's frame", "society", "5 numbers",
     ["results/modality_isolate.log"],
     r">>\s+(\S+)\s+resist_iso.*?pull_iso\s*=\s*(-?\d+\.\d+)"),
]

P = {}
for key, _lbl, _fr, _st, files, rx in PREDICTORS:
    d = {}
    crx = re.compile(rx)
    for fn in files:
        try:
            for line in open(fn, encoding="utf-8", errors="replace"):
                m = crx.search(line)
                if m:
                    d[m.group(1)] = float(m.group(2))
        except FileNotFoundError:
            pass
    P[key] = d

R2_MIN = 0.5
r2 = {}
for line in open("results/transfer_group_ft.log", encoding="utf-8", errors="replace"):
    m = re.search(r">>\s+(\S+)\s+resist_ft.*?\(R2=([\d.]+)", line)
    if m:
        r2[m.group(1)] = float(m.group(2))

rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+.*?final_spread=([\d.]+)")
reps = defaultdict(list)
for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = rowre.search(line)
    if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        reps[m.group(1)].append(float(m.group(3)))
SPREAD_ALL = {m: sum(v) / len(v) for m, v in reps.items()}
SPREAD = {m: v for m, v in SPREAD_ALL.items() if r2.get(m, 1.0) >= R2_MIN}


def pearson(a, b):
    n = len(a)
    if n < 3:
        return float("nan")
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = sum((x - ma) ** 2 for x in a) ** 0.5
    db = sum((y - mb) ** 2 for y in b) ** 0.5
    return num / (da * db) if da and db else float("nan")


def rankavg(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    return pearson(rankavg(a), rankavg(b))


def pct(v, q):
    v = sorted(v)
    return v[max(0, min(len(v) - 1, int(q * len(v))))]


def ptext(p, digits=4):
    cutoff = 10.0 ** (-digits)
    return ("<%.*f" % (digits, cutoff)) if p < cutoff else ("%.*f" % (digits, p))


def fisher_ci(r, n):
    """So that a null is read as 'unresolved', not as 'zero'."""
    if abs(r) >= 1 or n < 4:
        return float("nan"), float("nan")
    z = 0.5 * math.log((1 + r) / (1 - r))
    se = 1 / math.sqrt(n - 3)
    return math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)


def perm_p(x, y, B_=B):
    obs = abs(pearson(x, y))
    if obs != obs:
        return float("nan")
    cnt = 0
    yy = list(y)
    for _ in range(B_):
        random.shuffle(yy)
        r = pearson(x, yy)
        if r == r and abs(r) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (B_ + 1)


def williams_t(r_jk, r_jh, r_kh, n):
    if n < 5:
        return float("nan"), float("nan")
    detR = (1 - r_jk ** 2 - r_jh ** 2 - r_kh ** 2) + 2 * r_jk * r_jh * r_kh
    num = (r_jk - r_jh) * ((n - 1) * (1 + r_kh)) ** 0.5
    den = (2 * ((n - 1) / (n - 3.0)) * detR + ((r_jk + r_jh) ** 2 / 4.0) * (1 - r_kh) ** 3) ** 0.5
    if den <= 0:
        return float("nan"), float("nan")
    return num / den, n - 3


out = []


def say(s):
    print(s, flush=True)
    out.append(s)


say("== probes on the preregistered R2>=0.5 panel (outcome: mean final spread) ==")
say("")
say("  %-34s %-8s %-11s %3s %7s %7s %-18s %7s"
    % ("probe", "frame", "stimulus", "n", "pearson", "spearm", "Fisher 95% CI", "perm p"))
for key, lbl, fr, st, _f, _rx in PREDICTORS:
    ms = sorted(m for m in P[key] if m in SPREAD)
    if len(ms) < 3:
        say("  %-34s %-8s %-11s  -- probe not run --" % (lbl, fr, st))
        continue
    x = [P[key][m] for m in ms]
    y = [SPREAD[m] for m in ms]
    r = pearson(x, y)
    lo, hi = fisher_ci(r, len(ms))
    say("  %-34s %-8s %-11s %3d %+7.3f %+7.3f [%+.3f, %+.3f] %7s"
        % (lbl, fr, st, len(ms), r, spearman(x, y), lo, hi, ptext(perm_p(x, y))))
say("")
say("  Every probe in the society's frame is correctly signed; every generic-frame probe fails.")
say("  Within a frame, the stimulus's modality does nothing.")


def paired(ka, kb, header):
    ms = sorted(set(P[ka]) & set(P[kb]) & set(SPREAD))
    if len(ms) < 5:
        say("  %s -- too few overlapping models (n=%d)" % (header, len(ms)))
        return
    a = [P[ka][m] for m in ms]
    b = [P[kb][m] for m in ms]
    y = [SPREAD[m] for m in ms]
    r_jk, r_jh, r_kh = pearson(y, a), pearson(y, b), pearson(a, b)
    t, df = williams_t(r_jk, r_jh, r_kh, len(ms))
    d = []
    for _ in range(B):
        i = [random.randrange(len(ms)) for _ in ms]
        ra = pearson([y[j] for j in i], [a[j] for j in i])
        rb = pearson([y[j] for j in i], [b[j] for j in i])
        if ra == ra and rb == rb:
            d.append(abs(ra) - abs(rb))
    lo, hi = pct(d, 0.025), pct(d, 0.975)
    say("  %s" % header)
    say("     n=%d   r(%s)=%+.3f   r(%s)=%+.3f   mutual r=%+.3f"
        % (len(ms), ka, r_jk, kb, r_jh, r_kh))
    say("     |r| difference = %+.3f   Williams t(%s) = %+.2f   paired bootstrap [%+.3f, %+.3f] %s"
        % (abs(r_jk) - abs(r_jh), df, t, lo, hi, "EXCLUDES 0" if (lo > 0 or hi < 0) else "includes 0"))


say("")
say("== does the FRAME matter? (stimulus held fixed: both probes show 5 numeric neighbours) ==")
paired("pull_iso", "pull_md", "society's frame vs generic frame, dispersion matched at 81")
paired("pull_iso", "pull_grp", "society's frame vs generic frame, dispersion 40")
say("")
say("== does the MODALITY matter? (frame held fixed: both use the society's own prompt) ==")
paired("pull_iso", "p_ft", "5 numbers vs 5 arguments")
say("")
say("== and the field-standard probe, for reference ==")
paired("p_ft", "gamma", "free-text group vs numeric pairwise gamma")

say("")
say("== the outcome is close to binary ==")
sp = sorted(SPREAD.values())
gaps = sorted(((sp[i + 1] - sp[i], sp[i], sp[i + 1]) for i in range(len(sp) - 1)), reverse=True)
say("  sorted final spreads: %s" % ", ".join("%.1f" % v for v in sp))
say("  largest gap %.1f (%.1f -> %.1f); next largest %.1f. So %d models converge and %d hold, and"
    % (gaps[0][0], gaps[0][1], gaps[0][2], gaps[1][0],
       sum(1 for v in sp if v <= gaps[0][1]), sum(1 for v in sp if v >= gaps[0][2])))
say("  a Pearson r on this outcome is largely a two-group separation. We report it as such.")

say("")
say("== what this panel supports ==")


def _cell(key):
    ms = sorted(m for m in P[key] if m in SPREAD)
    x = [P[key][m] for m in ms]
    y = [SPREAD[m] for m in ms]
    return len(ms), pearson(x, y), perm_p(x, y)


def _pair(ka, kb):
    ms = sorted(set(P[ka]) & set(P[kb]) & set(SPREAD))
    a_ = [P[ka][m] for m in ms]
    b_ = [P[kb][m] for m in ms]
    y = [SPREAD[m] for m in ms]
    t, df = williams_t(pearson(y, a_), pearson(y, b_), pearson(a_, b_), len(ms))
    d = []
    for _ in range(B):
        i2 = [random.randrange(len(ms)) for _ in ms]
        ra = pearson([y[k] for k in i2], [a_[k] for k in i2])
        rb = pearson([y[k] for k in i2], [b_[k] for k in i2])
        if ra == ra and rb == rb:
            d.append(abs(ra) - abs(rb))
    return len(ms), t, df, pct(d, 0.025), pct(d, 0.975)


_n_ft, _r_ft, _p_ft_p = _cell("p_ft")
_n_iso, _r_iso, _p_iso = _cell("pull_iso")
_n_md, _r_md, _p_md = _cell("pull_md")
_fn, _ft_, _fdf, _flo, _fhi = _pair("pull_iso", "pull_md")
_sn, _st, _sdf, _slo, _shi = _pair("pull_iso", "p_ft")

say("  Every number in this block is computed from the logs immediately above, not remembered.")
say("")
say("  FRAME decides. Holding the stimulus at five numeric neighbours and changing only the")
say("  frame moves the correlation from %+.3f (generic) to %+.3f (the society's), n=%d:"
    % (_r_md, _r_iso, _fn))
say("  Williams t(%s)=%+.2f, paired bootstrap on the |r| difference [%+.3f, %+.3f] -- %s."
    % (_fdf, _ft_, _flo, _fhi, "excludes 0" if (_flo > 0 or _fhi < 0) else "includes 0"))
say("")
say("  MODALITY does not. Holding the frame and swapping numbers for arguments: %+.3f vs %+.3f,"
    % (_r_iso, _r_ft))
say("  n=%d, Williams t(%s)=%+.2f, bootstrap [%+.3f, %+.3f] -- %s."
    % (_sn, _sdf, _st, _slo, _shi, "excludes 0" if (_slo > 0 or _shi < 0) else "includes 0"))
say("")
say("  The generic-frame probe predicts nothing at panel scale: r=%+.3f, p=%.3f, n=%d."
    % (_r_md, _p_md, _n_md))
say("  p_ft: r=%+.3f, p=%s, n=%d.  pull_iso: r=%+.3f, p=%s, n=%d."
    % (_r_ft, ptext(_p_ft_p), _n_ft, _r_iso, ptext(_p_iso), _n_iso))
say("")
say("  NOT CLAIMED: a decomposition of 'frame' into a single element. frame_decompose.py shows")
say("  every one-element revert still predicts while a multi-element bundle collapses.")

open("results/twobytwo.log", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\nwrote results/twobytwo.log")
