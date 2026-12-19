"""T4 check: all_pairs_steps -- hand-counted map, and agreement with the env's own BFS.

    python checks/check_t4_grid_bfs.py

CPU, a few seconds. No torch needed.
"""

import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generative.replanning.grid_bfs import all_pairs_steps  # noqa: E402
from gym_simplegrid.envs.simple_grid_levels import SimpleGridEnv  # noqa: E402

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


# 1. Hand-made map. Wall in the middle column except the bottom row, so going from the
#    left column to the right column has to detour through the bottom.
#
#    row 0:  . # .
#    row 1:  . # .
#    row 2:  . . .
hand = np.array([[0, 1, 0],
                 [0, 1, 0],
                 [0, 0, 0]])
s = all_pairs_steps(hand)
expected = {
    ((0, 0), (0, 0)): 0,
    ((0, 0), (1, 0)): 1,
    ((0, 0), (2, 1)): 3,
    ((0, 0), (0, 2)): 6,   # down 2, right 2, up 2
    ((0, 2), (0, 0)): 6,   # symmetric
    ((1, 0), (1, 2)): 4,
    ((2, 1), (0, 2)): 3,
}
bad = {k: (s.get(k), v) for k, v in expected.items() if s.get(k) != v}
check("hand map: 7 hand-counted distances", not bad, f"got/expected {bad}" if bad else "")
check("hand map: wall cells have no entries", not any((0, 1) in k or (1, 1) in k for k in s))
check("hand map: 7 free cells -> 49 ordered pairs", len(s) == 49, f"got {len(s)}")

pocket = np.array([[0, 0, 1, 0],
                   [0, 0, 1, 1],
                   [0, 0, 0, 0],
                   [0, 0, 0, 0]])  # (0, 3) is walled off
p = all_pairs_steps(pocket)
check("unreachable pair is absent", ((0, 0), (0, 3)) not in p and ((0, 3), (0, 0)) not in p)
check("isolated cell reaches only itself", [k for k in p if k[0] == (0, 3)] == [((0, 3), (0, 3))])

# 2. Real maps: agree with the env's get_path_length on 200 random pairs of free cells.
random.seed(0)
for map_name in ("16x16_room_v1", "16x16_obstacles_v1_25p"):
    env = SimpleGridEnv(obstacle_map=map_name, max_level=14)
    t0 = time.time()
    steps = all_pairs_steps(env.obstacles)
    t_build = time.time() - t0
    free = [(int(r), int(c)) for r, c in zip(*np.nonzero(env.obstacles == 0))]
    mismatches = []
    for _ in range(200):
        a, b = random.sample(free, 2)
        env.agent_xy = env.start_xy = a
        env.goal_xy = b
        ref = env.get_path_length()          # -1 if unreachable
        ours = steps.get((a, b), -1)
        if ref != ours:
            mismatches.append((a, b, ref, ours))
    check(f"{map_name}: 200 random pairs match get_path_length", not mismatches,
          f"{len(free)} free cells, built in {t_build:.2f}s"
          + (f"; first mismatches {mismatches[:3]}" if mismatches else ""))
    t0 = time.time()
    all_pairs_steps(env.obstacles)
    check(f"{map_name}: second call is cached", time.time() - t0 < 0.01)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
