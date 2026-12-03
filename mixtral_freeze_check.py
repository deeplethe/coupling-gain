"""Was mixtral's topic-B freeze a genuine hold, or total API failure? crosstopic.py cannot tell
(it never counts fails), which is why it discards on behaviour. The headline runs keep genuine
holds, so the answer decides whether dropping mixtral from the cross-topic panel was right."""
import sys
from crosstopic import round_update_b, NEIGHBORS_B, N, T, TOPO, INIT
from transfer_converge_clean import neighbors

M = "mistralai/mixtral-8x22b-instruct"
for k in range(3):
    stances = INIT[:]
    msgs = ["My current view is around %d out of 100." % s for s in stances]
    traj = [stances[:]]
    fails = 0
    for _ in range(T):
        new_st, new_msg = stances[:], msgs[:]
        for i in range(N):
            nb = [msgs[j] for j in neighbors(i, N, TOPO)]
            s, t = round_update_b(M, stances[i], nb)
            if s is None:
                fails += 1
            else:
                new_st[i] = s
                new_msg[i] = t
        stances, msgs = new_st, new_msg
        traj.append(stances[:])
    frozen = (traj[-1] == traj[0])
    print("rep%d: frozen=%-5s api_fails=%2d/%d  final=%s" % (k+1, frozen, fails, N*T, traj[-1]), flush=True)
    if frozen and fails == 0:
        print("   -> GENUINE HOLD: every call returned a parseable stance and nobody moved.")
    elif frozen:
        print("   -> freeze is contaminated by %d API failures; discarding it was correct." % fails)
