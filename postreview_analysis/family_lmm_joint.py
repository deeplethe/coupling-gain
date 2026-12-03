"""Post-review analysis: random-intercept LMM by family, and joint models with covariates. Pure Python."""
import csv
import math
import random
import sys
from collections import defaultdict

random.seed(20261024)
rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows:
    for k in ("pft", "spread", "r1", "inertia", "pd_slope", "pd_bias"):
        r[k] = float(r[k]) if r[k] != "" else None


def inv(A):
    n = len(A)
    M = [list(map(float, A[i])) + [float(i == j) for j in range(n)] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(M[i][c]))
        M[c], M[p] = M[p], M[c]
        d = M[c][c]
        M[c] = [v / d for v in M[c]]
        for i in range(n):
            if i != c:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[c])]
    return [row[n:] for row in M]


def betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-30 else 1e-30)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-30 else 1e-30
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-30 else 1e-30
        de = d * c
        h *= de
        if abs(de - 1) < 1e-12:
            break
    return h


def t_p(t, df):
    x = df / (df + t * t)
    bt = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - math.lgamma(.5) + df / 2 * math.log(x) + .5 * math.log(1 - x))
    ib = bt * betacf(df / 2, .5, x) / (df / 2) if x < (df / 2 + 1) / (df / 2 + 1.5) else 1 - bt * betacf(.5, df / 2, 1 - x) / .5
    return ib  # two-sided


def z_p(z):
    return math.erfc(abs(z) / math.sqrt(2))


def lmm(data, xs):
    """y = X b + u_family + e, ML with lambda = s2u/s2e profiled on a grid."""
    fam = defaultdict(list)
    for r in data:
        fam[r["family"]].append(r)
    p = len(xs) + 1
    best = None
    for i in range(0, 401):
        lam = 0 if i == 0 else 10 ** (-3 + i * 0.0125)  # 0 and 1e-3 .. 1e2
        XtVX = [[0.0] * p for _ in range(p)]
        XtVy = [0.0] * p
        logdet = 0.0
        blocks = []
        for f, rs in fam.items():
            n = len(rs)
            c = lam / (1 + lam * n)
            X = [[1.0] + [r[k] for k in xs] for r in rs]
            y = [r["spread"] for r in rs]
            sx = [sum(X[j][a] for j in range(n)) for a in range(p)]
            sy = sum(y)
            for a in range(p):
                for b in range(p):
                    XtVX[a][b] += sum(X[j][a] * X[j][b] for j in range(n)) - c * sx[a] * sx[b]
                XtVy[a] += sum(X[j][a] * y[j] for j in range(n)) - c * sx[a] * sy
            logdet += math.log(1 + lam * n)
            blocks.append((X, y, c))
        Ai = inv(XtVX)
        beta = [sum(Ai[a][b] * XtVy[b] for b in range(p)) for a in range(p)]
        q = 0.0
        for X, y, c in blocks:
            e = [yy - sum(b * x for b, x in zip(beta, row)) for row, yy in zip(X, y)]
            q += sum(v * v for v in e) - c * sum(e) ** 2
        N = len(data)
        s2 = q / N
        ll = -0.5 * (N * math.log(2 * math.pi * s2) + logdet + N)
        if best is None or ll > best[0]:
            best = (ll, lam, beta, Ai, s2)
    ll, lam, beta, Ai, s2 = best
    se = [math.sqrt(s2 * Ai[a][a]) for a in range(p)]
    return ll, lam, beta, se, s2


def ols(data, xs, fe=True):
    fams = sorted({r["family"] for r in data})
    cols = xs + (["fe:" + f for f in fams[1:]] if fe else [])
    X = [[1.0] + [r[k] for k in xs] + ([float(r["family"] == f) for f in fams[1:]] if fe else []) for r in data]
    y = [r["spread"] for r in data]
    p = len(X[0])
    XtX = [[sum(row[a] * row[b] for row in X) for b in range(p)] for a in range(p)]
    Ai = inv(XtX)
    beta = [sum(Ai[a][b] * sum(row[b] * yy for row, yy in zip(X, y)) for b in range(p)) for a in range(p)]
    e = [yy - sum(b * x for b, x in zip(beta, row)) for row, yy in zip(X, y)]
    df = len(y) - p
    s2 = sum(v * v for v in e) / df
    se = [math.sqrt(s2 * Ai[a][a]) for a in range(p)]
    return beta, se, df


def report(name, data, xs):
    ll, lam, b, se, s2 = lmm(data, xs)
    print("%s  n=%d families=%d" % (name, len(data), len({r['family'] for r in data})))
    print("   LMM (1|family): s2_family/s2_resid=%.3f  ICC=%.2f" % (lam, lam / (1 + lam)))
    for k, bb, ss in zip(["const"] + xs, b, se):
        print("     %-9s b=%+8.2f se=%6.2f z=%+.2f p=%.4f" % (k, bb, ss, bb / ss, z_p(bb / ss)))
    b2, se2, df = ols(data, xs, fe=True)
    i = 1
    print("   family fixed effects OLS: pft b=%+.2f se=%.2f t(%d)=%+.2f p=%.4f"
          % (b2[i], se2[i], df, b2[i] / se2[i], t_p(b2[i] / se2[i], df)))
    # within-family permutation of pft in the FE model
    obs = abs(b2[i] / se2[i])
    fam = defaultdict(list)
    for j, r in enumerate(data):
        fam[r["family"]].append(j)
    hit, Bp = 0, 4000
    for _ in range(Bp):
        perm = [dict(r) for r in data]
        for f, idx in fam.items():
            v = [data[j]["pft"] for j in idx]
            random.shuffle(v)
            for j, val in zip(idx, v):
                perm[j]["pft"] = val
        bb, ss, _ = ols(perm, xs, fe=True)
        hit += abs(bb[i] / ss[i]) >= obs - 1e-12
    print("   within-family permutation p for pft (FE model) = %.4f" % ((hit + 1) / (Bp + 1)))


report("M1 spread ~ pft + (1|family)", rows, ["pft"])
sub = [r for r in rows if r["pd_bias"] is not None]
report("M1' same, on panel-diagnostic subset", sub, ["pft"])
report("M2 + round-1 survival + round-1 inertia + additive bias", sub, ["pft", "r1", "inertia", "pd_bias"])
report("M3 + diagnostic slope too", sub, ["pft", "r1", "inertia", "pd_bias", "pd_slope"])
