"""Is the frame effect just parse stability?

A reviewer asked the right question: the generic-frame probes might fail to emit a parseable
STANCE more often, and a probe with fewer usable points is a noisier probe. If so, "frame" would
be a story about output-format compliance rather than about the interaction, and the paper's
central claim would be an artifact of its own parser.

The rates do differ, so the question is live:
  p_ft      society frame, arguments   0.978
  pull_iso  society frame, numbers     0.972
  pull_md   generic frame, numbers     0.896

This tests three ways whether that 8-point gap can carry the effect:

  1. Does parse rate predict the outcome? If the frame effect were really parse stability, a
     model's parse rate would have to carry the signal itself.
  2. Does restricting to models that parse nearly perfectly under BOTH frames rescue pull_md? If
     pull_md is null only because it is noisy, it should recover where it is not noisy.
  3. Does pull_md's parse rate correlate with its own pull value? Non-random dropout that tracks
     the measured quantity is the mechanism by which this could bias a slope.

Pure re-analysis of released logs -- no API calls.

Usage: py parse_control.py    -> results/parse_control.log
"""
import re
import random
from collections import defaultdict

random.seed(20260620)
B = 20000
ATT = 30   # attempts per model: 5 own-values x 6 reps


def load(fn, pat):
    val, n = {}, {}
    for line in open(fn, encoding="utf-8", errors="replace"):
        m = re.search(pat, line)
        if m:
            val[m.group(1)] = float(m.group(2))
            n[m.group(1)] = int(m.group(3))
    return val, n


pft, n_pft = load("results/transfer_group_ft.log",
                  r">>\s+(\S+)\s+resist_ft.*?pull_ft\s*=\s*(-?\d+\.\d+)\s+\(R2=[\d.]+, n=(\d+)\)")
iso, n_iso = load("results/modality_isolate.log",
                  r">>\s+(\S+)\s+resist_iso.*?pull_iso\s*=\s*(-?\d+\.\d+)\s+\(R2=[\d.]+, n=(\d+)\)")
md, n_md = load("results/group_dispersion.log",
                r">>\s+(\S+)\s+resist_md.*?pull_md\s*=\s*(-?\d+\.\d+)\s+\(R2=[\d.]+, n=(\d+)\)")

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


out = []


def say(s):
    print(s, flush=True)
    out.append(s)


say("== is the frame effect an artifact of parse stability? ==")
say("")
say("   probe                              parsed/attempted   rate")
for lbl, n in (("p_ft      society frame, arguments", n_pft),
               ("pull_iso  society frame, numbers", n_iso),
               ("pull_md   generic frame, numbers", n_md)):
    say("   %-34s %5d/%-5d      %.3f" % (lbl, sum(n.values()), ATT * len(n), sum(n.values()) / (ATT * len(n))))
say("")
say("   The generic frame does parse worse. So the question is fair. Three tests:")
say("")

# 1. does parse rate itself predict the outcome?
ms = sorted(m for m in n_md if m in SP)
x = [n_md[m] / ATT for m in ms]
y = [SP[m] for m in ms]
say(">> 1. does pull_md's parse RATE predict final spread?  n=%d  r=%+.3f  p=%.3f"
    % (len(ms), pear(x, y), perm(x, y)))
ms2 = sorted(m for m in n_iso if m in SP)
say("      (and pull_iso's?                                 n=%d  r=%+.3f  p=%.3f)"
    % (len(ms2), pear([n_iso[m] / ATT for m in ms2], [SP[m] for m in ms2]),
       perm([n_iso[m] / ATT for m in ms2], [SP[m] for m in ms2])))
say("      If the frame effect were parse stability, the rate would have to carry the signal.")
say("")

# 2. restrict to models that parse near-perfectly under BOTH frames
clean = sorted(m for m in SP if n_md.get(m, 0) >= 28 and n_iso.get(m, 0) >= 28)
say(">> 2. restrict to models parsing >=28/30 under BOTH frames (n=%d):" % len(clean))
for lbl, d in (("pull_md  (generic frame)", md), ("pull_iso (society frame)", iso), ("p_ft", pft)):
    ms = [m for m in clean if m in d]
    if len(ms) >= 5:
        say("      %-26s n=%2d  r=%+.3f  p=%.4f"
            % (lbl, len(ms), pear([d[m] for m in ms], [SP[m] for m in ms]),
               perm([d[m] for m in ms], [SP[m] for m in ms])))
say("      If pull_md were null only from noise, it should recover where it is not noisy.")
say("")

# 3. is pull_md's dropout related to what it measures?
ms = sorted(m for m in n_md if m in md)
say(">> 3. does pull_md's parse rate correlate with pull_md itself?  n=%d  r=%+.3f  p=%.3f"
    % (len(ms), pear([n_md[m] / ATT for m in ms], [md[m] for m in ms]),
       perm([n_md[m] / ATT for m in ms], [md[m] for m in ms])))
say("      Non-random dropout tracking the measured quantity is how this could bias a slope.")

open("results/parse_control.log", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\nwrote results/parse_control.log")
