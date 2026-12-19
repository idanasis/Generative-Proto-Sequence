# Closed-loop integration log

Every change and decision made while implementing Phase 1 ([`PHASE1_TASKS.md`](PHASE1_TASKS.md)),
newest at the bottom. One line or a few per entry: what, where, why.

## Setup

- **Branch.** All Phase 1 work is on `docs/phase1-tasks`. Nothing is merged into `main`.
  The cluster clone is checked out on this branch too, so pull there only when no queued
  job would pick up unfinished code (`squeue --me`).
- **No pytest.** Each task gets a short script in `checks/`, run once on the cluster,
  with its output noted here.
- **Flag-off reference run.** Two identical CPU jobs, 25667923 and 25667924, run on
  unchanged code. Config: `room_v1`, `random_action_prob` 0.25, frozen pretrained 1/2/8
  decoder, `actor_lr` 1e-3, seed 123, deterministic, 20/20/20/50 pairs, 12k steps
  (3k exploration). The short run still covers training rollouts, both kinds of buffer
  writes, validation evals and the final test eval (with the cycle stop). Every later
  flag-off check reruns this exact command and must match it exactly. The two jobs first
  confirm that the run repeats at all.
  - *Result:* pending.

## T5: `Actor.embed()`

- `generative/models/actor_cnn.py`: new method `Actor.embed(obs)`, returning φ(s) as
  **head 0 minus its final Linear**: the last hidden layer after BatchNorm and activation,
  32-dim with the default layers.
- Runs in eval mode under `no_grad` and restores the previous train/eval mode in `finally`.
  Without that, a call during training would leave batch norm frozen.
- Additive only: `forward()` is unchanged and nothing calls `embed` yet, so runs are
  unaffected.
- Check: `checks/check_t5_embed.py` covers shape, read-only, mode restored, `forward`
  unchanged, eval-mode batch norm, and that it is the right layer. It builds the actor with
  `num_heads=1` (= `n_proto_plan_candidates` in every Phase 1 run).
  - *Result:* **9/9 PASS** on the cluster, committed as `f77142a`.

## T4: BFS step distances

- New package `generative/replanning/` (empty `__init__.py`) for all Phase 1 modules.
- `generative/replanning/grid_bfs.py`:
  - `all_pairs_steps(obstacles)` takes the env's 0/1 array (`env.unwrapped.obstacles`) and
    returns `{((r1,c1),(r2,c2)): steps}`. A cell to itself is 0, and unreachable pairs are
    left out (check with `.get(k, -1)`, which matches `get_path_length`'s −1).
  - One BFS from each free cell, cached by the map's contents.
  - Same move rule as `SimpleGridEnv.find_path` (4 neighbours, in bounds, free).
- Decision: input is the obstacle **array**, not a map name. T7 already holds an env, and
  this avoids a second copy of the map lookup.
- Offline only: nothing in training or eval imports it.
- Check: `checks/check_t4_grid_bfs.py` covers hand-counted distances on a 3×3 map with a
  detour, an unreachable cell, and agreement with `get_path_length` on 200 random pairs on
  both Phase 1 maps (`room_v1`, `obstacles_25p`).
  - *Result:* pending (run on the cluster).
