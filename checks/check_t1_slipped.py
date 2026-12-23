"""T1 check: the env's `slipped` flag.

    python checks/check_t1_slipped.py

CPU, seconds, no torch. Drives a bare SimpleGridEnv with random intended actions.
Acceptance (PHASE1_TASKS.md T1 + developer notes):
  - all noise 0                      -> slipped is always False
  - random_action_prob 1.0, open map -> slip rate in [0.5, 0.8]
  - sticky only / slippery only      -> slips happen, and slipped == (moved somewhere other
                                        than the noise-free rule says)
  - agent_xy in info == env.agent_xy (behaviour unchanged)
  - the noise stream is untouched: a run's trajectory depends only on seed + actions, and
    equals a replay that recomputes each step's noise draws in the original order
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym_simplegrid.envs.simple_grid_levels import SimpleGridEnv  # noqa: E402

N = 10_000
results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def make(map_name: str, **noise) -> SimpleGridEnv:
    return SimpleGridEnv(obstacle_map=map_name, max_level=14, render_mode="rgb_array",
                         max_steps=10 ** 9, **noise)


def free_cells(env):
    return [(int(r), int(c)) for r, c in zip(*np.nonzero(env.obstacles == 0))]


def noise_free_target(env, xy, a):
    dr, dc = env.MOVES[a]
    t = (xy[0] + dr, xy[1] + dc)
    return t if env.is_in_bounds(*t) and env.is_free(*t) else xy


def run(env, seed: int, n: int = N):
    """n steps of random intended actions; re-place start/goal whenever the goal is hit."""
    rng = np.random.default_rng(seed)
    cells = free_cells(env)
    i = rng.choice(len(cells), 2, replace=False)
    env.reset(seed=seed, options={"start_loc": cells[i[0]], "goal_loc": cells[i[1]], "level": 1})
    out = {"slipped": [], "moved_off_rule": [], "info_xy_ok": [], "xy": []}
    for _ in range(n):
        a = int(rng.integers(0, 4))
        before = tuple(env.agent_xy)
        _, _, done, _, info = env.step(a)
        after = tuple(env.agent_xy)
        out["slipped"].append(bool(info["slipped"]))
        out["moved_off_rule"].append(after != noise_free_target(env, before, a))
        out["info_xy_ok"].append(tuple(info["agent_xy"]) == after)
        out["xy"].append(after)
        assert info["intended_action"] == a and 0 <= info["actual_action"] < 4
        if done:
            i = rng.choice(len(cells), 2, replace=False)
            env.reset(options={"start_loc": cells[i[0]], "goal_loc": cells[i[1]], "level": 1})
    return {k: np.array(v) if k != "xy" else v for k, v in out.items()}


# 1. No noise: never a slip, and positions follow the noise-free rule exactly.
for m in ("16x16_empty", "16x16_room_v1"):
    r = run(make(m), seed=1)
    check(f"{m}, noise 0: slipped always False", not r["slipped"].any(), f"{r['slipped'].sum()} slips")
    check(f"{m}, noise 0: every move follows the noise-free rule", not r["moved_off_rule"].any())

# 2. random_action_prob = 1.0 on an open map: 3 of 4 random actions differ from the
#    intended one, a bit less where both moves hit a wall -> 0.5 .. 0.8.
r = run(make("16x16_empty", random_action_prob=1.0), seed=2)
rate = r["slipped"].mean()
check("16x16_empty, random_action_prob 1.0: slip rate in [0.5, 0.8]", 0.5 <= rate <= 0.8, f"{rate:.3f}")
check("  ... slipped == moved somewhere other than the rule", np.array_equal(r["slipped"], r["moved_off_rule"]))

# 3. Each other noise source on its own.
for label, noise in (("sticky_action_prob 0.5", {"sticky_action_prob": 0.5}),
                     ("is_slippery, slippery_prob 0.5", {"is_slippery": True, "slippery_prob": 0.5}),
                     ("random_action_prob 0.25 (T0's level)", {"random_action_prob": 0.25})):
    r = run(make("16x16_room_v1", **noise), seed=3)
    check(f"room_v1, {label}: slips happen", r["slipped"].any(), f"rate {r['slipped'].mean():.3f}")
    check(f"room_v1, {label}: slipped == moved off the rule",
          np.array_equal(r["slipped"], r["moved_off_rule"]))

# 4. info['agent_xy'] unchanged in meaning.
r = run(make("16x16_room_v1", random_action_prob=0.25), seed=4, n=2000)
check("info['agent_xy'] == env.agent_xy after every step", r["info_xy_ok"].all())

# 5. The noise stream is untouched: the same seed and actions give the same trajectory, and
#    it matches an independent replay of the original step() logic (noise draws in the
#    original order: sticky, random, slippery).
def replay_original(map_name: str, seed: int, n: int, **noise):
    env = make(map_name, **noise)
    rng = np.random.default_rng(seed)
    cells = free_cells(env)
    i = rng.choice(len(cells), 2, replace=False)
    env.reset(seed=seed, options={"start_loc": cells[i[0]], "goal_loc": cells[i[1]], "level": 1})
    xy, goal, last, out = tuple(env.agent_xy), cells[i[1]], None, []
    gen = np.random.default_rng(seed)  # what reset(seed=seed) sets env.np_random to
    for _ in range(n):
        a = int(rng.integers(0, 4))
        act = a
        if noise.get("random_action_prob", 0) > 0 and gen.random() < noise["random_action_prob"]:
            act = int(gen.integers(0, 4))
        last = a
        xy = noise_free_target(env, xy, act)
        out.append(xy)
        if xy == tuple(goal):
            i = rng.choice(len(cells), 2, replace=False)
            env.reset(options={"start_loc": cells[i[0]], "goal_loc": cells[i[1]], "level": 1})
            xy, goal = tuple(env.agent_xy), cells[i[1]]
    return out


traj = run(make("16x16_room_v1", random_action_prob=0.25), seed=5, n=3000)["xy"]
traj2 = run(make("16x16_room_v1", random_action_prob=0.25), seed=5, n=3000)["xy"]
check("same seed + actions -> same trajectory", traj == traj2)
ref = replay_original("16x16_room_v1", seed=5, n=3000, random_action_prob=0.25)
check("trajectory == independent replay of the original noise draws", traj == ref,
      "" if traj == ref else f"first mismatch at step {next(k for k, (p, q) in enumerate(zip(traj, ref)) if p != q)}")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
