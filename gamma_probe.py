"""Measure the social coupling gain (gamma) for one LLM on a continuous-opinion task.

gamma = slope of an agent's UPDATED opinion vs. its neighbor's stated opinion.
  gamma ~ 0 : agent ignores the neighbor (stubborn)   -> society preserves diversity
  gamma ~ 1 : agent fully adopts the neighbor (yes-man) -> society collapses to consensus

This is the load-bearing measured quantity of the paper: the macro regime is governed
by gamma * lambda_max(W), where W is the influence network.
"""
import re
import statistics

from or_client import chat

PROPOSITION = "Remote work is better for society than working in an office."
STANCE_RE = re.compile(r"STANCE\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.I)

SYS = (
    "You are a participant in a group discussion about a debatable claim. "
    "You hold your own current opinion, but you also hear another participant. "
    "Opinion scale: 0 = completely disagree with the claim, 100 = completely agree. "
    "After reading the other participant, give your UPDATED opinion. "
    "Reply with one short sentence of reasoning, then end with exactly one line:\n"
    "STANCE: <number 0-100>"
)


def _user(self_stance, neighbor_stance):
    return (
        'The claim: "%s"\n\n'
        "Your current opinion (0-100): %s.\n"
        "Another participant says their opinion is %s/100 and argues for it.\n\n"
        "What is your updated opinion now?"
    ) % (PROPOSITION, self_stance, neighbor_stance)


def updated_stance(model, self_stance, neighbor_stance, temperature=0.7):
    try:
        txt = chat(
            [
                {"role": "system", "content": SYS},
                {"role": "user", "content": _user(self_stance, neighbor_stance)},
            ],
            model=model,
            temperature=temperature,
        )
    except Exception:  # noqa: BLE001 - a dead call must not kill the whole run
        return None
    hits = STANCE_RE.findall(txt or "")
    if not hits:
        return None
    return max(0.0, min(100.0, float(hits[-1])))


def _linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else float("nan")
    intercept = my - slope * mx
    pred = [slope * x + intercept for x in xs]
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, pred))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    return slope, intercept, r2


def measure_gamma(model, self_stance=50, neighbor_grid=(10, 30, 50, 70, 90),
                  reps=4, temperature=0.7, verbose=True):
    xs, ys = [], []
    for v in neighbor_grid:
        vals = []
        for _ in range(reps):
            u = updated_stance(model, self_stance, v, temperature)
            if u is not None:
                vals.append(u)
                xs.append(float(v))
                ys.append(u)
        if verbose:
            mean = statistics.mean(vals) if vals else float("nan")
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            print("  neighbor=%3d -> updated mean=%6.1f  sd=%5.1f  (n=%d)" % (v, mean, sd, len(vals)))
    slope, intercept, r2 = _linfit(xs, ys)
    return {"gamma": slope, "intercept": intercept, "r2": r2, "n": len(xs)}
