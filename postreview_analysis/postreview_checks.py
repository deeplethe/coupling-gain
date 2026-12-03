"""Analyses added after review. Read-only over released logs; run from the repository root."""
import glob
import math
import random
import re
from collections import defaultdict

random.seed(20261024)
B = 20000
R2_MIN = 0.5
NEW = set("""anthropic/claude-sonnet-4.5 anthropic/claude-3-haiku openai/gpt-4o openai/gpt-4o-mini
openai/o3-mini openai/gpt-5 google/gemma-3-12b-it google/gemma-3-4b-it
meta-llama/llama-3.2-3b-instruct meta-llama/llama-3.2-11b-vision-instruct qwen/qwen3-30b-a3b
qwen/qwen3-14b deepseek/deepseek-r1-distill-llama-70b microsoft/wizardlm-2-8x22b
amazon/nova-pro-v1 amazon/nova-lite-v1 perplexity/sonar
nousresearch/hermes-3-llama-3.1-70b""".split())


def family(m):
    v = m.split("/")[-1].lower()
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


def load(files, pat, r2pat=None):
    d, r2 = {}, {}
    for fn in files:
        try:
            for line in open(fn, encoding="utf-8", errors="replace"):
                m = re.search(pat, line)
                if m:
                    d[m.group(1)] = float(m.group(2))
                    g = re.search(r"\(R2=([\d.]+)", line)
                    if g:
                        r2[m.group(1)] = float(g.group(1))
        except FileNotFoundError:
            pass
    return d, r2


P, R2 = {}, {}
for k, files, pat in [
    ("gamma", ["results/gamma_reps.log", "results/open_gamma.log", "results/open_gamma2.log",
               "results/open_gamma3.log"], r">>\s+(\S+)\s+gamma\s*=\s*(-?\d+\.\d+)"),
    ("pull_grp", ["results/transfer_group.log"], r">>\s+(\S+)\s+resist_slope.*?pull_to_centre\s*=\s*(-?\d+\.\d+)"),
    ("pull_md", ["results/group_dispersion.log"], r">>\s+(\S+)\s+resist_md.*?pull_md\s*=\s*(-?\d+\.\d+)"),
    ("p_ft", ["results/transfer_group_ft.log"], r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)"),
    ("pull_iso", ["results/modality_isolate.log"], r">>\s+(\S+)\s+resist_iso.*?pull_iso\s*=\s*(-?\d+\.\d+)"),
]:
    P[k], R2[k] = load(files, pat)
pft, r2ft = P["p_ft"], R2["p_ft"]

rowre = re.compile(r">>\s+(\S+)\s+cond=(\S+)\s+rep\d+\s+init_spread=([\d.]+)\s+final_spread=([\d.]+)\s+traj=(\S+)")
fs, trajs = defaultdict(list), defaultdict(list)
for line in open("results/transfer_converge_clean.log", encoding="utf-8", errors="replace"):
    m = rowre.search(line)
    if m and m.group(2) in ("complete/spread/N6", "complete/spread/N6/open"):
        fs[m.group(1)].append(float(m.group(4)))
        trajs[m.group(1)].append([[float(x) for x in r.split(",")] for r in m.group(5).split("|")])
SP = {m: sum(v) / len(v) for m, v in fs.items()}


def pear(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    num = sum((p - mx) * (q - my) for p, q in zip(x, y))
    d = (sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y)) ** 0.5
    return num / d if d else float("nan")


def rk(v):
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


def spear(x, y):
    return pear(rk(x), rk(y))


def perm(x, y, f=pear, b=B):
    o = abs(f(x, y))
    c = 0
    yy = list(y)
    for _ in range(b):
        random.shuffle(yy)
        if abs(f(x, yy)) >= o - 1e-12:
            c += 1
    return (c + 1) / (b + 1)


def fisher(r, n):
    z = 0.5 * math.log((1 + r) / (1 - r))
    se = 1 / math.sqrt(n - 3)
    return math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)


def q(v, a):
    v = sorted(v)
    return v[int(a * (len(v) - 1))]


def resid(v, on):
    mv, mo = sum(v) / len(v), sum(on) / len(on)
    sxx = sum((p - mo) ** 2 for p in on)
    beta = sum((p - mo) * (q_ - mv) for p, q_ in zip(on, v)) / sxx if sxx else 0.0
    return [q_ - (mv + beta * (p - mo)) for p, q_ in zip(on, v)]


GATED = sorted(m for m in pft if m in SP and r2ft.get(m, 1.0) >= R2_MIN)
print("gated panel n=%d" % len(GATED))

# ---------------- A. round 2 alone, family structure ----------------
print("\n== A. round 2 (prospective) alone ==")
R2M = [m for m in GATED if m in NEW]
x, y = [pft[m] for m in R2M], [SP[m] for m in R2M]
print("n=%d r=%+.3f" % (len(R2M), pear(x, y)))
fams = defaultdict(list)
for m in R2M:
    fams[family(m)].append(m)
print("families:", ", ".join("%s(%d)" % (f, len(v)) for f, v in sorted(fams.items())))
lofo = []
for f in sorted(fams):
    ms = [m for m in R2M if family(m) != f]
    r = pear([pft[m] for m in ms], [SP[m] for m in ms])
    lofo.append((r, f, len(ms)))
    print("  drop %-11s n=%2d r=%+.3f" % (f, len(ms), r))
print("LOFO range: %+.3f .. %+.3f" % (min(lofo)[0], max(lofo)[0]))
fx = [sum(pft[m] for m in v) / len(v) for f, v in sorted(fams.items())]
fy = [sum(SP[m] for m in v) / len(v) for f, v in sorted(fams.items())]
rf = pear(fx, fy)
print("family means: k=%d r=%+.3f Fisher95=[%+.3f,%+.3f] perm p=%.4f"
      % (len(fx), rf, *fisher(rf, len(fx)), perm(fx, fy)))
bs = []
keys = sorted(fams)
for _ in range(B):
    d = [random.choice(keys) for _ in keys]
    a = [fx[keys.index(k)] for k in d]
    b_ = [fy[keys.index(k)] for k in d]
    r = pear(a, b_)
    if r == r:
        bs.append(r)
print("family-mean bootstrap 95%% [%+.3f,%+.3f]" % (q(bs, .025), q(bs, .975)))
round1_fams = {family(m) for m in GATED if m not in NEW}
unseen = sorted(f for f in fams if f not in round1_fams)
print("round-2 families with no round-1 member:", unseen,
      [(m, pft[m], SP[m]) for m in R2M if family(m) in unseen])

# leave-one-family-out cross-validated prediction on the full gated panel
print("\n-- leave-one-family-out CV (fit OLS on other families, predict held-out family) --")
allf = defaultdict(list)
for m in GATED:
    allf[family(m)].append(m)
pred = {}
for f, ms in allf.items():
    tr = [m for m in GATED if family(m) != f]
    tx, ty = [pft[m] for m in tr], [SP[m] for m in tr]
    mx, my = sum(tx) / len(tx), sum(ty) / len(ty)
    b1 = sum((a - mx) * (c - my) for a, c in zip(tx, ty)) / sum((a - mx) ** 2 for a in tx)
    for m in ms:
        pred[m] = my + b1 * (pft[m] - mx)
pv, av = [pred[m] for m in GATED], [SP[m] for m in GATED]
print("CV r(pred, actual) n=%d: %+.3f  perm p=%.4f" % (len(GATED), pear(pv, av), perm(pv, av)))
mae_cv = sum(abs(a - b_) for a, b_ in zip(pv, av)) / len(av)
mae_null = sum(abs(a - sum(av) / len(av)) for a in av) / len(av)
print("CV MAE %.1f vs mean-only %.1f" % (mae_cv, mae_null))
pv2, av2 = [pred[m] for m in R2M], [SP[m] for m in R2M]
print("CV r on round-2 models only n=%d: %+.3f" % (len(R2M), pear(pv2, av2)))

# ---------------- B. deflation control off the ceiling ----------------
print("\n== B. partial r(p_ft, spread | round-1 survival) off the ceiling ==")
R1 = {}
for m, ts in trajs.items():
    v = []
    for t in ts:
        s0, s1 = max(t[0]) - min(t[0]), max(t[1]) - min(t[1])
        if s0 > 0:
            v.append(s1 / s0)
    if v:
        R1[m] = sum(v) / len(v)
for label, cut in [("all", 9.9), ("round1<1.00", 1.0), ("round1<0.99", 0.99), ("round1<0.95", 0.95)]:
    ms = [m for m in GATED if m in R1 and R1[m] < cut]
    xa, xr, yy = [pft[m] for m in ms], [R1[m] for m in ms], [SP[m] for m in ms]
    ra, ry = resid(xa, xr), resid(yy, xr)
    print("  %-12s n=%2d raw r=%+.3f  r(pft,r1)=%+.3f  partial r=%+.3f perm p=%.4f"
          % (label, len(ms), pear(xa, yy), pear(xa, xr), pear(ra, ry), perm(ra, ry)))

# ---------------- C. Table 3 gate variants + paired bootstrap ----------------
print("\n== C. Table 3 under different gates ==")
KEYS = ["gamma", "pull_grp", "pull_md", "p_ft", "pull_iso"]


def cell(k, ms):
    ms = [m for m in ms if m in P[k] and m in SP]
    if len(ms) < 4:
        return "--"
    x, y = [P[k][m] for m in ms], [SP[m] for m in ms]
    return "n=%2d r=%+.3f p=%.4f" % (len(ms), pear(x, y), perm(x, y, b=5000))


universe = sorted(set(SP))
for name, sel in [
    ("ungated", lambda k: universe),
    ("p_ft gate (paper)", lambda k: [m for m in universe if r2ft.get(m, 1.0) >= R2_MIN]),
    ("own-probe gate", lambda k: [m for m in universe if R2[k].get(m, 1.0) >= R2_MIN]),
]:
    print(" ", name)
    for k in KEYS:
        print("     %-9s %s" % (k, cell(k, sel(k))))
COMMON = [m for m in universe if all(m in P[k] and R2[k].get(m, 1.0) >= R2_MIN
                                     for k in ("pull_md", "p_ft", "pull_iso"))]
print("  common gate (md, ft, iso each R2>=0.5, same models), n=%d" % len(COMMON))
for k in ("pull_md", "p_ft", "pull_iso"):
    print("     %-9s %s" % (k, cell(k, COMMON)))
print("  R2 ranges: " + "; ".join("%s %.2f-%.2f (n<0.5: %d)" % (k, min(R2[k].values()), max(R2[k].values()),
                                                                 sum(1 for v in R2[k].values() if v < .5))
                                  for k in KEYS if R2[k]))
print("  corr(R2_ft, p_ft) on ungated: %+.3f" % pear([r2ft[m] for m in universe if m in pft],
                                                       [pft[m] for m in universe if m in pft]))


def paired_boot(a, b, ms):
    ms = [m for m in ms if m in P[a] and m in P[b] and m in SP]
    d_r, d_abs = [], []
    for _ in range(B):
        s = [random.choice(ms) for _ in ms]
        y = [SP[m] for m in s]
        ra, rb = pear([P[a][m] for m in s], y), pear([P[b][m] for m in s], y)
        if ra == ra and rb == rb:
            d_r.append(ra - rb)
            d_abs.append(abs(ra) - abs(rb))
    y = [SP[m] for m in ms]
    obs = pear([P[a][m] for m in ms], y) - pear([P[b][m] for m in ms], y)
    return len(ms), obs, (q(d_r, .025), q(d_r, .975)), (q(d_abs, .025), q(d_abs, .975))


GATE_FT = [m for m in universe if r2ft.get(m, 1.0) >= R2_MIN]
for gname, ms in [("ungated", universe), ("p_ft gate", GATE_FT), ("common gate", COMMON)]:
    for a, b, lab in [("pull_iso", "pull_md", "frame (iso - md)"), ("p_ft", "pull_iso", "modality (ft - iso)"),
                      ("p_ft", "pull_md", "ft - md")]:
        n, o, ci, cia = paired_boot(a, b, ms)
        print("  %-11s %-20s n=%d  dr=%+.3f  95%%[%+.3f,%+.3f]  d|r| 95%%[%+.3f,%+.3f]"
              % (gname, lab, n, o, ci[0], ci[1], cia[0], cia[1]))

# ---------------- D. power of the registered frame contrast ----------------
print("\n== D. registered frame contrast: observed + post-hoc power ==")


def williams(r13, r23, r12, n):
    det = 1 - r12 ** 2 - r13 ** 2 - r23 ** 2 + 2 * r12 * r13 * r23
    rb = (r13 + r23) / 2
    return (r13 - r23) * math.sqrt((n - 1) * (1 + r12) / (2 * (n - 1) / (n - 3) * det + rb ** 2 * (1 - r12) ** 3))


def contrast(ms):
    ms = [m for m in ms if m in P["pull_iso"] and m in P["pull_md"] and m in SP]
    a, b, y = [P["pull_iso"][m] for m in ms], [P["pull_md"][m] for m in ms], [SP[m] for m in ms]
    return len(ms), pear(a, y), pear(b, y), pear(a, b)


n2, r13, r23, r12 = contrast(R2M)
print("round 2: n=%d r(iso,sp)=%+.3f r(md,sp)=%+.3f r(iso,md)=%+.3f Williams t(%d)=%+.2f"
      % (n2, r13, r23, r12, n2 - 3, williams(r13, r23, r12, n2)))
R1M = [m for m in GATED if m not in NEW]
n1, s13, s23, s12 = contrast(R1M)
print("round 1 (effect source): n=%d r(iso,sp)=%+.3f r(md,sp)=%+.3f r(iso,md)=%+.3f" % (n1, s13, s23, s12))


def chol3(S):
    L = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(i + 1):
            s = S[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            L[i][j] = math.sqrt(s) if i == j else s / L[j][j]
    return L


TCRIT = {12: (2.179, 1.782), 13: (2.160, 1.771), 11: (2.201, 1.796)}
for lab, (a13, a23, a12) in [("round-1 effect", (s13, s23, s12)), ("pooled effect", contrast(GATED)[1:])]:
    S = [[1, a12, a13], [a12, 1, a23], [a13, a23, 1]]
    L = chol3(S)
    two, one = 0, 0
    sims = 5000
    tc2, tc1 = TCRIT[n2 - 3]
    for _ in range(sims):
        rows = []
        for _ in range(n2):
            z = [random.gauss(0, 1) for _ in range(3)]
            rows.append([sum(L[i][k] * z[k] for k in range(3)) for i in range(3)])
        iso, md, sp = [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]
        t = williams(pear(iso, sp), pear(md, sp), pear(iso, md), n2)
        two += abs(t) > tc2
        one += t < -tc1
    print("  power at n=%d under %s (r13=%+.2f r23=%+.2f r12=%+.2f): two-sided %.2f, one-sided %.2f"
          % (n2, lab, a13, a23, a12, two / sims, one / sims))

# ---------------- E. continuous outcome: per-round decay, and shorter T ----------------
print("\n== E. continuous outcomes ==")


def lam(t):
    s0 = max(t[0]) - min(t[0])
    ratios = [(max(r) - min(r)) / s0 for r in t[1:]]
    best, be = None, 1e9
    for i in range(0, 1301):
        L_ = i / 1000.0
        e = sum((rt - L_ ** (k + 1)) ** 2 for k, rt in enumerate(ratios))
        if e < be:
            best, be = L_, e
    return best


LAM = {m: sum(lam(t) for t in ts) / len(ts) for m, ts in trajs.items()}
ms = [m for m in GATED if m in LAM]
x, y = [pft[m] for m in ms], [LAM[m] for m in ms]
print("per-round retention lambda (fit s_t/s_0 = lambda^t): n=%d pearson=%+.3f p=%.4f spearman=%+.3f p=%.4f"
      % (len(ms), pear(x, y), perm(x, y), spear(x, y), perm(x, y, spear)))
print("  lambda range %.3f-%.3f; r(lambda, final spread)=%+.3f" % (min(y), max(y), pear(y, [SP[m] for m in ms])))
for T in range(1, 5):
    st = {}
    for m in ms:
        v = [max(t[T]) - min(t[T]) for t in trajs[m] if len(t) > T]
        st[m] = sum(v) / len(v)
    yy = [st[m] for m in ms]
    print("  spread after T=%d: pearson=%+.3f p=%.4f spearman=%+.3f p=%.4f"
          % (T, pear(x, yy), perm(x, yy, b=5000), spear(x, yy), perm(x, yy, spear, b=5000)))
bulk = [m for m in ms if pft[m] <= 0.10]
print("  bulk (p_ft<=0.10) n=%d: final spread pearson=%+.3f spearman=%+.3f; lambda pearson=%+.3f"
      % (len(bulk), pear([pft[m] for m in bulk], [SP[m] for m in bulk]),
         spear([pft[m] for m in bulk], [SP[m] for m in bulk]),
         pear([pft[m] for m in bulk], [LAM[m] for m in bulk])))

# ---------------- F. additive drift in the Prop.1-violating cells ----------------
print("\n== F. does an additive drift fit the cells Prop. 1 cannot produce? ==")
cells, seen = [], set()
rep_re = re.compile(r"^\s+(\S+)\s+init=\d+\s+rep\d+\s+init_mean=([\d.]+)\s+final_mean=([\d.]+)")
sum_re = re.compile(r">>\s+(\S+)\s+slope=(-?[\d.]+)\s+bias=([-+][\d.]+)")
data = defaultdict(list)
for p in sorted(glob.glob("results/panel_diagnostic*.log")):
    cur = defaultdict(list)
    for line in open(p, encoding="utf-8", errors="replace"):
        g = rep_re.search(line)
        if g:
            cur[g.group(1)].append((float(g.group(2)), float(g.group(3))))
        g = sum_re.search(line)
        if g and g.group(1) not in seen:
            seen.add(g.group(1))
            cells.append((g.group(1), float(g.group(2)), float(g.group(3))))
            data[g.group(1)] = cur[g.group(1)]
TC = {6: 2.447, 7: 2.365, 8: 2.306, 5: 2.571, 4: 2.776}
viol = [c for c in cells if abs(c[2]) > 80 * abs(1 - c[1])]
print("cells=%d violating=%d" % (len(cells), len(viol)))
n_drift, n_slope1, n_bias, n_ftest = 0, 0, 0, 0
for m, s, b in viol:
    pts = data[m]
    n = len(pts)
    xs, ys = [a for a, _ in pts], [c for _, c in pts]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((a - mx) ** 2 for a in xs)
    b1 = sum((a - mx) * (c - my) for a, c in zip(xs, ys)) / sxx
    b0 = my - b1 * mx
    rss_free = sum((c - b0 - b1 * a) ** 2 for a, c in zip(xs, ys))
    se_b1 = math.sqrt(rss_free / (n - 2) / sxx) if rss_free > 0 else 0.0
    slope_has_1 = abs(b1 - 1) <= TC.get(n - 2, 2.4) * se_b1 + 1e-9
    d = [c - a for a, c in zip(xs, ys)]
    dm = sum(d) / n
    sd = math.sqrt(sum((v - dm) ** 2 for v in d) / (n - 1))
    bias_nonzero = abs(dm) > TC.get(n - 1, 2.3) * sd / math.sqrt(n)
    rss_drift = sum((v - dm) ** 2 for v in d)
    # F test: drift (slope fixed at 1, 1 param) nested in free line (2 params)
    F = ((rss_drift - rss_free) / 1) / (rss_free / (n - 2)) if rss_free > 0 else float("inf")
    drift_ok = F < {7: 5.59, 6: 5.99, 5: 6.61}.get(n - 2, 5.6)
    n_slope1 += slope_has_1
    n_bias += bias_nonzero
    n_ftest += drift_ok
    n_drift += slope_has_1 and bias_nonzero
    print("  %-40s n=%d slope=%.2f [+/-%.2f] bias=%+.1f  slope-CI-has-1=%s bias!=0=%s  F=%.2f drift-adequate=%s"
          % (m.split("/")[-1], n, b1, TC.get(n - 2, 2.4) * se_b1, dm, slope_has_1, bias_nonzero, F, drift_ok))
print("of %d violating cells: slope CI contains 1 in %d; bias CI excludes 0 in %d; both (pure drift) %d; "
      "F-test does not reject slope=1 in %d" % (len(viol), n_slope1, n_bias, n_drift, n_ftest))
