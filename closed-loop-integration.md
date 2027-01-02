# Closed-loop integration log

Every change and decision made while implementing Phase 1 ([`PHASE1_TASKS.md`](PHASE1_TASKS.md)),
newest at the bottom. One line or a few per entry: what, where, why.

This is the chronological record, including dead ends and fixes. **For the current state read
`PHASE1_TASKS.md` (Status) and `EVIDENCE.md` §12.0 first.** Entries written before a result
came in say so; the result is added further down, not edited in place.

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
  - *Result:* 25667924 was **OOM-killed at 8 GB** partway through training, and 25667923
    has the same limit. My mistake: training jobs here request 24 GB (`r0`, `j1`).
  - **Rerun from an untouched tree.** By then the cluster clone had pulled additive
    Phase 1 code (`Actor.embed`, `return_hidden`). A reference taken from changed code
    can't prove that flags-off code matches the original. So the reference runs from a git
    worktree at **`11f00f7`** (this branch's base, = `main`'s Python), 24 GB, two identical
    jobs as before.
  - Rerun: jobs **25668855 / 25668856**, worktree `~/gps-ref`. Plain `python` with
    `gps_env` (not `poetry run`, which may not find the env in a new folder). The decoder
    checkpoint is read from the main clone by absolute path. Every later flag-off check uses
    this exact command.
  - The two landed on **different CPU types** (`ise-cpu-intl-15`, `ise-cpu256-31`). If
    their logs differ, suspect per-CPU floating-point differences before anything else,
    and rerun both on one machine type (`--nodelist`). Either way, later flag-off checks
    must run on the same machine type as the reference they're compared against.
  - *Result:* both finished, but **they do not repeat**. `grep -iE
    "success|reward|saved to"` gives 256 vs 258 lines, and the files differ. A different
    *count* means the runs behaved differently, not just that run names or timings in the
    text differ. Cause not yet known; machine type is the prime suspect. Until it's
    resolved, no flag-off check can be trusted, so T1 and T3 wait.
  - **Where they split:** the training episode lines (`global_step=...`) are identical for
    the first 18 episodes, then differ from **global_step 1346**. Learning starts at step
    1000. So env, dataset and exploration seeding are fine, and the learning path differs.
    Two candidates: floating-point differences between the CPU types, compounding through
    updates (likely), or an unseeded random source in the update step (a real bug).
  - **Decision: a flag-off check is one job on one node, not a stored reference.** New
    `sbatch/r_flagoff_check.sbatch <dir_A> <dir_B> [extra flags for B]`. It runs A then B
    back to back with the same config, filters both logs down to training-episode,
    success and reward lines (run names masked), and prints `IDENTICAL` or the first
    differing lines. Both runs get the same hardware, so a difference can only come from
    the code. A stored reference would only be valid on the node type that produced it.
    - Step 1: `r_flagoff_check ~/gps-ref ~/gps-ref` (same code twice) tells the two
      candidates apart.
    - Later checks: `r_flagoff_check ~/gps-ref ~/Generative-Proto-Sequence`.
  - **Step 1 result, job 25677278 (same code twice, one node): DIFFERENT.** Even the final
    test evals disagree (mean visited-position count 0.0 vs 0.667). **Not hardware.**
    Something in the learning path is unseeded or nondeterministic.
    - Ruled out by reading the code: replay sampling (`ReplayMemory.sample` →
      `random.sample`, seeded by `set_seed`), and the env RNG (seeded on the first vector
      reset, consistent with 18 identical episodes).
    - **Suspect:** `set_seed` sets `os.environ["PYTHONHASHSEED"]` at runtime. Python fixes
      its str/bytes hash seed at interpreter startup, so this does nothing, and iteration
      order of any str-keyed set or dict varies between runs. Not yet shown to be the cause.
    - Next: find the first differing `global_step` in the `.cmp` files. Then rerun
      `r_flagoff` with `PYTHONHASHSEED=123` exported before `python` starts.
  - **Root cause found (not `PYTHONHASHSEED`).** Same node (AMD EPYC 7763): training
    episodes are identical up to **global_step 5019**, right after the first val eval at
    5000.
    - `eval_model` builds a **fresh env per evaluation** (`gps_simplegrid_levels.py:519`)
      and calls `envs.reset()` **without a seed** (`:535`). The env's generator is created
      as `np.random.default_rng()` (unseeded, `simple_grid_levels.py:317`) and is only
      seeded by `reset(seed=...)`.
    - Under `random_action_prob > 0`, eval noise is therefore drawn from OS entropy. Eval
      also decodes with sampling, which uses the global torch RNG. A different number of
      plans leaves that RNG in a different state, so **training diverges from the first
      eval on**.
    - The cross-node split at step 1346 (before any eval) is a separate effect: Intel vs
      AMD floating-point. Same-node runs remove it.
  - **Consequences beyond Phase 1:**
    - **No noisy test number in this repo repeats exactly** (T0's included). They are
      reproducible only statistically.
    - T9's "open-loop row must reproduce T0" can only mean "within noise".
    - A seeded eval reset would fix it. It changes eval behaviour, so it belongs behind a
      default-off flag, and it would make T9's arms repeatable. To propose in T9; not
      changed now.
  - **Fix for the flag-off check: noise 0** in `r_flagoff_check.sbatch` (the reason is in
    its header). At noise 0 the eval env never draws a random number. Noise paths are
    covered by their own checks (T1's slip rate). No training code changed. Next: rerun
    `r_flagoff ~/gps-ref ~/gps-ref` to confirm `IDENTICAL`.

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
  - *Result:* **9/9 PASS** on the cluster (`8842476`). All-pairs BFS builds in 0.08 s
    (`room_v1`, 160 free cells) and 0.06 s (`obstacles_25p`, 147).

## T5 follow-up

- `Config.actor_use_batchnorm_linear_layers` defaults to **False**, and no sbatch file turns
  it on, so the real actors have no batch norm. The eval-mode handling in `embed()` stays
  (it covers runs that do use batch norm). The T5 check tested with batch norm on, which is
  the stricter case.

## T6: target head

- **Development checkpoints** (frozen 1/2/8, lr 1e-4, levels 1–14, 100 pairs, seed 123):
  - `room_v1`: `runs/SimpleGrid-v0__gps_simplegrid_levels__sage-dragon-136` (job 24545029)
  - `obstacles_25p`: `runs/SimpleGrid-v0__gps_simplegrid_levels__young-lion-140` (job 24659564)
  - Frozen runs save only `actor` and `critic`. The decoder is the pretrained `.pt`.
- `mingpt_decoder.py`: new `return_hidden=False` option on `GPT.forward` and
  `_forward_trunk`. When set, they also return the hidden states after `ln_f`, before
  `head`. With the default, the return value is unchanged, so existing callers are
  unaffected.
- `generative/replanning/target_head.py`:
  - **"Last token" = position L, the plan's last action** (z prefix at 0, action i at
    i+1). That hidden state has seen z and the whole plan, and it is the one that predicts
    EOS. The position is looked up per sample. Padding is EOS, and causal attention keeps
    it from reaching position L.
  - The hidden state is read with a **teacher-forced pass over the executed (trimmed)
    plan**, not cached during generation. It is one cheap pass, and T8 must feed the head
    exactly the same thing.
  - `TargetHead` has two modes:
    - `hidden`: the spec, `Linear(8 → 32)`, 288 params.
    - `hidden+start`: ĝ = φ(s₀) + Linear([h; φ(s₀)]), zero-initialised, so it starts
      exactly at the φ(s₀) baseline.
    - Why the second mode: h is only 8-dim and may not carry where the plan starts. The
      fit trains both, keeps the one with lower held-out MSE, and reports all numbers.
  - Saved as `{config, state_dict, meta}`, so `load_target_head()` rebuilds the head
    without needing its shape passed in.
- `fit_target_head.py` (repo root, takes the same flags as `eval_checkpoint.py`):
  - Fits on rollouts from the **train** pairs and reports on the **val** pairs (different
    pairs), with the same seed-123 split the run trained on.
  - Its own single-env loop, executing whole plans open loop with no cycle stop. A bare
    env, not the vector env, so the end observation is never replaced by an auto-reset
    observation.
  - **Noise-free collection by default** (`--collect_random_action_prob 0`). The head
    learns where a plan *should* end; under noise, the executed end is not that.
  - **Only complete plans are used.** A plan cut by reaching the goal or by the step limit
    has no observed "intended end". The cut count is printed.
  - Plans are **sampled (Gumbel, as in training), 5 rollouts per pair** by default, for
    more varied data. `--no-sample_plans` decodes by argmax.
  - Plan trimming is the same as `eval_model` (`trim_action_sequence_from_eos_tokens`): a
    leading EOS is replaced by the next token, and an all-EOS plan becomes `[DOWN]`,
    counted as `invalid_all_eos`.
  - Training: full-batch Adam, lr 1e-2, 3000 steps. The actor and decoder are frozen; the
    embedding target is computed under `no_grad`.
  - Output: a table of held-out MSE, median and mean L2 for the baseline ĝ = φ(s₀) and both
    heads. The best head is saved to `<run_dir>/target_head.pt`.
- Check: `checks/check_t6_target_head.py`, plumbing only, random weights. It covers: the
  default return values unchanged, `head(hidden) == logits`, padded batch == one-by-one,
  index = L, param count, and residual mode == baseline at init.
  - *Result:* **12/12 PASS** on the cluster (`5658931`).
- The dev runs loaded the plain `gptVAE_l1_h2_e8_..._seed42.pt` (from the `=== J1` header
  of job 24545029), not `.best.pt` or `.mid.pt`.
- Fits: jobs 25668189 (`room_v1`) and 25668190 (`obstacles_25p`), CPU.
  - *Result:* **both crashed at startup**, before collecting anything:
    `AttributeError: 'SimpleGridEnv' object has no attribute 'start_xy'`. `load_models()`
    called `encode()` on a fresh env to read the observation shape, and `start_xy` only
    exists after `reset()`.
  - **Fix:** the probe env is reset with the first train pair before `encode()`. A new
    helper, `pair_options(pair)`, builds the reset options and is used everywhere
    `fit_target_head.py` and `bfs_check.py` reset an env.
  - Rerun, jobs 25668328/29: **crashed again**, inside `reset()`:
    `ValueError: Unsupported rendering mode None`. `reset()` and `step()` always call
    `render()`, which accepts only `"human"` or `"rgb_array"`, and the constructor's
    default is `None`. Training never hits this because `gym.make` passes `"rgb_array"`.
  - **Fix:** every bare env now comes from one factory, `make_grid_env(cfg, random_action_prob)`
    in `fit_target_head.py`, also used by `bfs_check.py`. It passes `render_mode="rgb_array"`
    and the same reward, encoding, observability and `max_steps` settings as `make_env`. The
    encodings already matched; the reward strategy didn't, but these scripts don't use
    rewards. Matching by construction is safer.
  - **Process change:** both crashes were in paths no check script exercised (the checks
    never built a real env). From now on, a submit is preceded by a **smoke run on the
    login node**: same script, 3 pairs, a few steps, output to `/tmp`. It takes seconds and
    covers every env, model and file path the real run uses.
  - **Smoke run** (`96a1a78`, login node, 3 pairs): **SMOKE OK** for both T6 and T7, 83 s
    for T6 including setup. The numbers mean nothing on 3 pairs, but one pattern is worth
    watching: the spec head (`hidden` alone) came out ~30× *worse* than the φ(s₀) baseline,
    and `hidden+start` came out 0.71×.
  - **Decision: no render bypass.** A no-op `render()` subclass for speed was written and
    dropped. Correctness doesn't need it, and the smoke run can't separate setup time from
    rollout time. Real fits are submitted with `--time=0-06:00:00` instead of 2 h.
  - Third run, jobs **25668819 / 25668820**: **done**, 617 s / 213 s. Results in
    `EVIDENCE.md` §12.2:
    - `room_v1`: held-out MSE 0.0028 → **0.0015 (0.53×)**, median 0.202 → 0.157.
    - `obstacles_25p`: MSE 0.0032 → **0.0020 (0.63×)**, but median 0.153 → 0.157,
      slightly *worse*. The head helps on large misses only.
    - `hidden+start` was kept on both maps. The spec head (`hidden` alone) is close
      (0.0016 / 0.0021).
    - Target error ≈ one step's worth of distance, which bounds what T8 can detect.
    - Held-out error < fit error in every row, because val pairs give more short plans
      from failing episodes. The pairs are disjoint, so it's not a leak, but the held-out
      mean is weighted toward failing episodes.
- **Observation encoding (found while fixing):** `encode()` marks three cells: start (red
  tile), goal, and agent. So an observation depends on the episode's start cell, not only on
  the agent and goal. This matters for anything that builds observations by hand (T7).

## T7: BFS check

- `fit_target_head.py`: model and split loading moved into `load_models()`, so T7 reuses
  it unchanged. Behaviour is identical.
- `bfs_check.py` (repo root, same flags as `fit_target_head.py`):
  - **"Real states" = one real val pair (start and goal fixed), agent moved to every free
    cell.** One `Actor.embed` batch per pair, then every pair of cells is compared with the
    T4 BFS steps. 10 pairs, one per distinct goal.
    - **Fixed before the first run:** the first version reset with `start_loc = c` for each
      cell, so the start marker always sat under the agent. That state never occurs
      mid-episode, where the start tile stays visible at its own cell. Now the pair is reset
      once and only `agent_xy` changes.
  - First run, jobs 25668212/13: same startup crash as T6 (shared `load_models()`).
  - **Smoke run exposed a measurement flaw. Fixed before the first real run.** On one goal,
    the median L2 rises with steps up to about 5–6 (0.165, 0.243, 0.308, 0.352, 0.374) and
    then **goes flat at about 0.37**. Two consequences:
    - **The "steps" unit.** The all-pairs median of L2/steps (0.033) is dominated by the
      many long, flat pairs, so it is ~5× too small. Errors expressed in it are inflated
      ~5× (0.28 read as "8.5 steps"). Errors are now reported as **multiples of m1**, the
      1-step median distance (0.28 = 1.7 × m1). `per_step` is still printed, marked as
      not used.
    - **Decision: the T7 gate uses the Spearman for pairs ≤ 5 steps, not all pairs.**
      Deviations the monitor must catch are 1–2 steps, and the long-pair plateau drags the
      all-pairs number down regardless of how well short distances are ordered (smoke:
      all-pairs 0.16, ≤5 steps 0.27). Both are printed. The ≤5-step one decides, and the
      plot title shows both. This overrides the "correlation ≥ ~0.7" wording in
      `PHASE1_TASKS.md` T7, which doesn't say over which pairs.
    - New output line: "median L2 grows up to N steps, then flat". The monitor can't tell
      a deviation of N steps from a larger one, so this caps what the distance can see.
  - Smoke run on the fixed script (`714977a`): **SMOKE OK**, all new lines present
    (≤5-step ρ marked as the one that decides, "grows up to 6 steps", errors as × m1).
  - **Real run, jobs 25677196 / 25677197: gate FAILS on both maps.** Spearman (≤ 5 steps)
    0.201 `room_v1`, 0.161 `obstacles_25p`. m1 0.128 / 0.148, about half the plateau.
    Target error 1.19 / 1.06 × m1. Full table in `EVIDENCE.md` §12.2.
    - Per the task's rule: the **temporal-distance term (doc 4.3) comes before T8**. T1
      and T3 don't depend on this and can go ahead, but they're blocked separately by the
      flag-off check above.
  - **Decision (user): no new learned component yet. First try minimal changes:**
    other readouts of the actor (option 1) and cosine distance (option 2).
  - `bfs_check.py --sweep` (off by default; parts 1 and 2 unchanged either way). On the
    same cell pairs, it scores every actor readout with both Euclidean and cosine
    distance. The readouts: `cnn`, `pos_agent` (the agent's sinusoidal position encoding
    alone), `cnn+pos` (the heads' input, ~11k-dim), each hidden layer `h<i>_<dim>`, and
    `z_out` (the decoder's input z). Each row reports ρ (≤ 5 steps), ρ (all), how many
    steps the distance keeps growing, and m1/far (1-step distance ÷ median at ≥ 10 steps;
    lower = more range left for counting). Sorted by ρ (≤ 5), written to `layers.csv`.
    - Distances are computed as full n×n matrices per pair (`torch.cdist` / cosine), so
      the 11k-dim readouts take seconds.
    - Built-in consistency check: row `h3_32` / euclid is exactly part 1's readout,
      distance and pairs, so it must reproduce part 1's ρ.
    - `cell_obs()` split out of `cell_embeddings()` so part 1 and the sweep build the same
      observations. Part 1's behaviour is unchanged.
    - Not a monitor change. A readout other than `h3_32` would also need its own target
      head before T8.
  - **Sweep results**, 6 checkpoints (2 dev, 4 T0), jobs 25788541–46. They ran on the GPU
    partition: the CPU partition was full (0 idle nodes, ~2,200 pending, FairShare 0.013),
    and the scripts still compute on CPU (no `--cuda`). The GPU limit was **3** concurrent
    jobs, not the 5 in CLAUDE.md.
    - The smoke run's consistency check passed: the `h3_32` euclid row matched part 1.
    - Best learned readout: `h1_512` cosine, ρ (≤ 5) 0.46–0.55. **None reaches 0.7.**
    - `pos_agent` 0.92–0.94, identical per map: the fixed coordinate encoding. It can't see
      walls and has no Atari counterpart, so it's a grid-only reference, not a candidate.
    - Cosine > Euclidean on every readout. Distance information fades with depth.
    - **Verdict: options 1+2 don't fix T7.** Full table in `EVIDENCE.md` §12.2.
  - **Sweep, round 2 (user: 0.55 is close, try more cheap transforms).** The best learned
    readout, `h1_512`, is one Linear + leaky ReLU on top of `cnn+pos`, and `cnn+pos`
    contains the exact position encoding (ρ 0.94). So the position information is there,
    mixed with policy features. New untrained variants, all inside `--sweep`:
    - `h<i>pre_<d>`: each hidden layer **before** its activation.
    - Distances `l1`, `z-euclid`, `z-cosine`. `z-` = z-score each feature dimension over
      the episode's cells first, so high-variance dimensions can't drown the rest.
      `DISTANCES` holds all five.
    - **Selection rule, against picking a lucky max:** choose the winner on the 2 dev
      checkpoints only, then confirm it unchanged on the 4 T0 ones. With ~60 variants, the
      raw maximum over all 6 checkpoints is optimistic.
    - Output goes to `bfs_sweep2/`, so round 1 is kept.
    - Route 1 (the slip-detection script) still decides; ρ is the proxy.
  - **Round 2 results** (jobs 25788861–66): winner on dev = **`h1pre_512` z-cosine**
    (0.696 / 0.649). Unchanged on T0: **0.721, 0.692, 0.691, 0.688**, at the gate. All-pairs
    0.55–0.76. Caveats: the z-stats were per-episode (a peek; re-measure with fixed stats
    from rollouts), and the gain likely rides on the coordinate encoding in the input, so
    it's grid-specific. Full table in `EVIDENCE.md` §12.2.
    - Consequence for T6/T8: the target head predicts φ = `h3_32`. Using `h1pre_512`
      z-cosine as the monitor's distance would need a head refit in that space, and the
      monitor would compare with cosine.
  - **Atari note:** standard Atari input is pixel frames (or 128 RAM bytes), with no
    agent-coordinate encoding. The grid actor computes one (`pos_agent`) from the cell with
    value 10. So the `h1pre` z-cosine gain most likely does not transfer as-is.
  - The smoke-test command was wrong. `python ... | tail && echo "SMOKE OK"` tests
    `tail`'s exit code, so it printed `SMOKE OK` even when Python crashed (no env
    active). Fixed with `set -o pipefail`. A fresh login shell needs `module load anaconda`
    before `source activate gps_env`.
  - Reports Spearman for **all pairs** and for **pairs ≤ 5 steps apart**. The monitor only
    sees small deviations, so the local number matters as much as the global one.
  - Reports the median L2 per BFS step, plus the median L2 at exactly 1 step and at 2 steps.
    Those two are the margin candidates m.
  - Part 2 loads `<run_dir>/target_head.pt` and reports ‖ĝ − φ(s_end)‖ on held-out
    rollouts, as a median and in steps (median / per-step median), next to the φ(s₀)
    baseline.
  - Spearman uses a numpy average-rank implementation, so scipy isn't needed. Sanity check:
    ρ = 1.0 for a monotone pair and −1.0 for a reversed one.
  - Output in `<run_dir>/bfs_check/`: `pairs.csv`, `steps_vs_l2.png` (one series:
    jittered pairs plus a median line), and `summary.txt` with the recommendation line.
  - (These last bullets are the script's original spec. *Result:* see "Real run, jobs
    25677196 / 25677197" above: the gate fails.)

## Route 1: slip-detection check

The decision that matters for T8: which signal rises after a real slip and stays quiet otherwise.
T7's ρ is only a proxy for that.

- `fit_target_head.py`: the head-training loop moved into `train_head(h, e0, e_end, mode,
  cfg, device)`. Behaviour unchanged. It's shared so every embedding space gets its head
  fitted the same way.
- New `slip_check.py` (repo root, same flags as `fit_target_head.py`, plus `--noise`, default
  0.25 = T0's level):
  1. Fits a target head (`hidden+start`) in each embedding space, on noise-free rollouts
     from the train pairs.
  2. Rolls out **open loop under noise** on the val pairs (bare env, 3 episodes per pair).
     At each step, ground truth `slipped` = the executed move did not land where the
     intended move would have (same rule as `step()`; no RNG draw, so the env's noise
     stream is untouched).
  3. At every step where the monitor could act (after action t, with actions left),
     label = **a slip has happened since this plan started** (T3's false-alarm
     definition, inverted). No guards; this is raw signal quality.
  4. Scores each signal by ROC AUC and by the false-alarm rate on clean steps at 50% / 80%
     detection.
- Signals (higher = replan):
  - `phi`: d_t − d_0 in φ = `h3_32` space, Euclidean.
  - `h1pre_z`: the same in `h1pre_512` space, cosine, **z-score statistics fixed from the
    noise-free train rollouts**. This removes the T7 sweep's per-episode peek.
  - `pos_agent`: the same in the coordinate encoding. A grid-only reference, not a
    candidate.
  - `surprise`: Q(s₀, plan) − [rewards so far + Q(s_t, remaining actions)]. Critic only,
    no new network, nothing grid-specific. Remaining actions = the raw one-hot rows from
    t on, padded with EOS, the same shape as the buffer's move-start sub-sequences.
  - `revisits`: cells re-entered within the current plan (the cycle-stop signal).
- Plans whose raw tokens don't line up with the executed actions (all-EOS, or a leading EOS
  that trimming replaced) are excluded, because the critic suffix would be wrong. Counts
  are printed.
- Refuses to run if `include_actor_embedding_in_critic_input` is on, since the critic would
  need the real z.
- Unit-checked here: AUC is 1.0 for a perfect ranking, 0.0 reversed, 0.5 on ties. FA@TPR
  behaves as expected. Everything else needs the cluster smoke run.
- Added signals (user: also try the cosine variants): `phi_cos` (h3_32 cosine), `h1_cos`
  (h1_512 cosine, sweep round 1 best), `h1_z` (h1_512 z-scored cosine). Each gets its own
  target head. Pick the winner on the dev checkpoints and confirm on T0, as with the sweep.
- **Naming:** this step is **T7b: choose the monitor signal**, added to the status table.
  It sits between T7 (failed) and T8 (builds the monitor on the winner).
- Smoke test on the login node (`6275441`): **killed** (`Terminated`) after the decoder loaded,
  probably by the login node's watchdog for long or CPU-heavy processes. Output piped to
  `tail` is block-buffered, so where it stopped wasn't visible.
  - Added timestamped `stage(...)` prints (flushed) at every phase of `slip_check.py`.
  - Smoke tests for this script now run as a short job with `python -u`, not on the login
    node.
- **Smoke test passed** (job 25789275, `6275441`, 3 pairs): all 8 signals produced values,
  0 plans excluded, 77 monitor steps (28.6% with a slip), **9 s** total. So the login-node
  kill was the watchdog, not a slow script.
- Added a column per signal: **catch rate / false-alarm rate at `signal > 0`**, its natural
  threshold. The FA@50/80 columns can't describe a whole-number signal like `revisits`:
  reaching 50% detection there means firing at ≥ 0, i.e. everywhere (FA = 1.0), which hides
  how it does at ≥ 1.
- **Full run, 6 checkpoints: no embedding signal detects slips** (AUC 0.48–0.58), **including
  `pos_agent`** (exact coordinates). So the embedding isn't the bottleneck; the target head
  and/or the dₜ − d₀ end-state rule is. Best: `revisits` 0.64–0.68. `surprise` at chance.
  Table in `EVIDENCE.md` §12.2b.
- Proposed next (not built): an **oracle-target diagnostic** in `slip_check.py`.
  - ĝ = e(the plan's true intended end state) separates head error from rule weakness.
  - ‖e(sₜ) − e(ŝₜ)‖ against the intended state at step t is Option B's per-step check with
    a perfect predictor.
  - Intended states come from chaining `intended_cell`. No training.
- **Oracle diagnostic built** (user: yes), in `slip_check.py`:
  - Rollouts now also record the plan's **intended path**: `intended_cell(env, a, frm=ideal)`
    is chained from the plan's start cell with `step()`'s own rule (no RNG draw).
    `obs_with_agent_at()` renders each intended cell into this episode's observation (start
    and goal unchanged, real position restored). If the episode ends mid-plan, the intended
    path is still finished to the plan's end.
  - Two signals per embedding: `<emb>@end*` (end-state rule with ĝ = e(true intended end))
    and `<emb>@step*` (‖e(sₜ) − e(intended state at t)‖, Option B's per-step rule with a
    perfect predictor). Not deployable; they say where the bottleneck is.
  - Built-in sanity check: `pos_agent@step*` should be near-perfect, since it is > 0 exactly
    when the actual cell differs from the intended one.
  - How to read it: `@end*` high → target head is the bottleneck. Only `@step*` high →
    the end-state rule can't work on ~3-action plans; go per-step (Option B). Both low →
    the embedding can't see a 1-cell slip; the temporal-distance term (§4.3) is needed.
- **Correction (smoke run 25819181):** `@step*` scored AUC 1.000 for every embedding, and it
  must, by construction. The label "slipped so far" means the agent is off its intended cell,
  so actual and intended observations differ (distance > 0) exactly then, for any
  deterministic embedding. So `@step*` is a **sanity row / ceiling only**, not a test of the
  embedding. My earlier reading ("only `@step*` high → go per-step") was wrong. A per-step
  rule's real test is a *learned* predictor's error against the 1-cell distance (m1 from
  T7), which needs Option B's predictor. Docstring and summary text fixed. The cosine `@step*`
  ">0 FA" of 0.3–0.4 is rounding (1 − cos of identical vectors ≈ 1e-16).
- `@end*` is the informative oracle. Smoke run: AUC 0.73–0.88 with the true end, against
  0.43–0.64 with the head's ĝ. So the target head is a big part of the problem, and even a
  perfect target leaves the end-state rule short of perfect. To confirm on the full run.
- Flag-off check at noise 0 (25788465, `ise-cpu-intl-12`, same code twice): reported
  DIFFERENT, but **only two wall-clock timing lines differ** ("average/std inference time per
  decision (successful episodes only)"). The filter's `success` pattern caught them. All
  `global_step` lines and all success/reward lines are identical.
  - **Verdict: at noise 0, on one node, training reproduces exactly.** The eval-noise fix was
    the whole story; there's no second unseeded source. **T1 and T3 are unblocked.**
  - Fix: `norm()` in `r_flagoff_check.sbatch` now drops any line mentioning time or
    seconds. The next run of the check should print `IDENTICAL` with no code change.

## T1: `slipped` flag + counts

- **Env** (`simple_grid_levels.py`, `step()`): before the move, `intended_xy` is computed with
  the same move rule as the move itself. It's pure arithmetic and **draws nothing from
  `np_random`**, so the noise stream and every trajectory are unchanged. `step()`'s info now
  has `slipped` (actual cell ≠ intended cell, so a noisy action landing in the same place is
  not a slip), `intended_action` and `actual_action`. `get_info()` (and `agent_xy`) is
  unchanged. It covers random, sticky and slippery noise, since it compares positions.
- **Counting** (`gps_simplegrid_levels.py`):
  - `count_slips(infos)` sums `slipped` and adds the terminal step's flag from `final_info`
    (vector-env autoreset).
  - `eval_model`: slips per plan from `total_infos`. A **cycle stop** = the plan executed
    fewer actions than it had and the episode didn't end (the only other early exit there).
    Per-episode counts cover **all** episodes, not only successful ones. Means go to a
    module-level `PHASE1_EVAL_STATS` (overwritten per call), because `eval_model`'s return
    tuple is unpacked in several places and is left unchanged.
  - Logged: test summary lines `... mean slips per episode` and `... mean cycle stops per
    episode`; validation/train summary `... mean slips per episode`; `test_metrics` keys
    `<tag>/mean_slips_per_episode` and `<tag>/mean_cycle_stops_per_episode` (so also
    tensorboard and the wandb summary mirror); training `charts/episodic_slips`
    (tensorboard).
- **Rule kept: no existing log line changes.** New numbers go on new lines. The flag-off
  check diffs `global_step` / success / reward lines, and the new lines match none of its
  patterns.
- Check: `checks/check_t1_slipped.py` (no torch, seconds). It covers: noise 0 → never a slip
  and every move follows the rule; random 1.0 on `16x16_empty` → slip rate in [0.5, 0.8];
  sticky only, slippery only, and random 0.25 each produce slips, with `slipped` == "moved
  off the rule"; `info['agent_xy']` == `env.agent_xy`; **noise stream untouched** (the
  trajectory equals an independent replay of the original noise draws, same seed).
  - *Result:* **15/15 PASS** on the cluster. Slip rates: random 1.0 → 0.750 (open map);
    random 0.25 → 0.179 (≈ 0.25 × ¾, minus wall cases); sticky 0.5 → 0.347; slippery 0.5
    → 0.477. The trajectory matches the replay of the original noise draws exactly.
- **End-to-end eval** (`eval_checkpoint.py`, `astral-salad-154`, 100 test pairs; jobs
  25820021 / 25820022):

  | | noise 0.25 | noise 0 |
  |---|---|---|
  | slips/episode, deterministic / stochastic pass | 8.76 / 9.2 | **0.0 / 0.0** |
  | cycle stops/episode | 1.62 / 2.9 | 0.0 / **1.34** |
  | success | 0.54 / 0.60 | 0.31 / 0.58 |

  - T1's "done when" is met: nonzero under noise, exactly 0 without, no crash in the changed
    eval path.
  - **Cycle stops are not purely a slip reaction:** 1.34 per episode at noise 0 in the
    stochastic pass (sampled plans that double back get cut). Keep that in mind when T9
    compares the monitor with the existing cycle stop.
  - Side note: at noise 0 the deterministic pass scores 0.31. A noise-trained actor with
    argmax decoding seems to get stuck without noise. n = 100 pairs, so not a result.
- Flag-off: job 25819507 tests B = `8ad997d` (before T1), so it covers T5–T7 code only. **T1
  needs its own flag-off run** after it.

## T3: monitor scaffold, part A (evaluation)

- **Split** (decision): part A = module + config + **eval-loop hook** + metrics, which is
  everything T9 (eval-time closed loop) needs. Part B = the training-loop hook plus the
  replay-buffer fix for cut plans, needed only for T10. It's the riskiest edit, so it gets
  its own review.
- **Pluggable signals** (user's request). `generative/replanning/monitor.py`:
  - A `Signal` gives one number per step: `start(ctx) → s₀`, `value(ctx) → sₜ`.
  - The monitor fires iff **step > warmup and (sₜ − s₀ > margin) held on `debounce`
    consecutive steps**. One rule covers distances (T8: dₜ − d₀ > m) and counts.
  - Built in: `oracle_slip` (slips so far, from T1's `slipped`; the plan doc §4.6 upper
    bound, not deployable) and `revisits` (cells re-entered in this plan). Test mode
    `every_k` fires after exactly k actions.
  - `register_signal(name, factory)` lets T8 add learned signals without touching the loops.
  - **Never fires after a plan's last action** (nothing to cut; that's a normal plan end).
  - The signal updates on every step, including warm-up, so cumulative signals stay right.
- **Config** (all default off): `replan_monitor="off"`, `replan_warmup=2`,
  `replan_margin=0.0`, `replan_debounce=2`, `replan_every_k=1`. `eval_checkpoint.py`
  inherits them.
- **Eval hook** (`decoder_utils.get_reward_per_sequence`, new `monitor=None` kwarg):
  `monitor.start(...)` before the first action, and `monitor.should_replan(...)` after each
  action that didn't end the episode. On True it `break`s, exactly like the cycle stop, so
  the caller replans from the current state. The check runs **after** an action and the cycle
  check **before** the next, so the two never claim the same exit. With `monitor=None` every
  added line is skipped.
- **Metrics** (`eval_model`): `mean_replans_per_episode` (monitor exits only) and
  `mean_false_alarms_per_episode` (monitor exits with no slip since that plan started). The
  T1 cycle-stop count now excludes monitor exits. Same logging places as T1 (test print
  lines, `test_metrics` → tensorboard + wandb summary).
- ⚠ Until part B: `replan_monitor` affects **evaluation only**. In a training run it would
  also change the val evals (and so checkpoint selection) while the training loop ignores
  it. Don't train with it on before part B. *(Resolved by T10a: the training loop now uses
  it too.)*
- Check: `checks/check_t3_monitor.py`, pure Python. **19/19 PASS locally**: every_k, never
  after the last action, warmup / margin / debounce, the signal updating during warm-up,
  revisits, the per-plan reset, a registered signal, and bad configs rejected.
- To do: an end-to-end eval (every_k=1 → decoder generations ≈ episode length and replans >
  0; oracle_slip → false alarms = 0) and a flag-off run. *(Both done: "T3 end-to-end" below,
  and flag-off 25823182 IDENTICAL.)*
- **Decision (user): the oracle is a diagnostic only.** It stays out of T8 and T9: no oracle
  baseline, and no "headroom from the oracle" in any result table. (The user considers the
  plan doc §4.6 "oracle that replans exactly when a slip happens" baseline should have been
  removed from the doc.) T9's references are the task list's: open loop (monitor off) and
  replan-every-step (`every_k=1`). `oracle_slip` stays in the code only as the **T3 plumbing
  test** (its false alarms must be exactly 0). It's labelled that way in `monitor.py` and in
  the config help. The same applies to `slip_check.py`'s `@end*` / `@step*`: diagnostics, not
  results.

## T8: `embedding_a` (Phase 1, Option A)

- **Direction (user):** the main goal is the plan doc's Phase 1 as written: Option A (actor
  embedding φ + decoder target head) with the end-state monitor and its guards, through T8 and
  T9, even though T7/T7b found the signal weak. The oracle may be run **once**, for
  comparison only.
- `monitor.py`, `EmbeddingTarget` signal (mode `embedding_a`):
  - **At plan start:** ĝ = TargetHead(decoder hidden at the plan's last action, φ(s₀)),
    and s₀ = d₀ = ‖φ(s₀) − ĝ‖.
  - **After each action:** sₜ = dₜ = ‖φ(sₜ) − ĝ‖.
  - So the monitor fires on dₜ − d₀ > m, with the T3 guards (plan doc §4.4 rule).
  - φ = `Actor.embed` (T5); the head is a T6 head in φ space (`--target_head_path`).
  - ĝ is computed once per plan and is not updated if the plan is cut (dev note on T6).
- The plan's latent z is known only in `eval_model`, so it sets `monitor.next_plan_ctx =
  {"z": ...}` (the selected candidate) right before the plan runs; `start()` merges and
  clears it. `ReplanMonitor` takes an optional `signal` instance for signals that need
  networks. `make_monitor(cfg, actor, decoder, device)` builds `embedding_a`.
- Plan actions fed to the head = the trimmed executed plan, the same as T6's fitting data.
- **Margin m** per checkpoint = its T7 m1 (1-step median distance; `bfs_check` summary).
  T9 sweeps m and 2m.
- Not done yet: the doc's "with longer plans use max(0.5·d₀, m)". Plans are ~3 actions;
  add it if T9 shows long plans dominating false alarms.
- Done-when (T8): a noise-free eval fires rarely; a noisy eval fires more and mostly after
  slips (report the false-alarm share).

## T3 end-to-end + the one oracle comparison

`eval_checkpoint.py`, `astral-salad-154` (T0, `room_v1` #1), 100 test pairs, noise 0.25, on
`632d620`. Jobs 25820626 (`every_k`) and 25820628 (`oracle_slip`). Off baseline = T1 run 25820021.
Deterministic / stochastic pass:

| monitor | success | gen/ep (finished eps) | replans/ep (all eps) | false alarms/ep | slips/ep |
|---|---|---|---|---|---|
| off | 0.54 / 0.60 | 9.0 / 12.7 | — | — | 8.8 / 9.2 |
| `every_k` 1 | 0.40 / 0.58 | 28.8 / 31.9 | 55.5 / 47.7 | 45.6 / 39.0 | 10.2 / 9.0 |
| `oracle_slip` (comparison only) | 0.57 / 0.56 | 10.4 / 12.6 | 6.7 / 6.8 | **0.0 / 0.0** | 9.0 / 9.0 |

- **T3 part A verified end to end.** The oracle has exactly 0 false alarms, so the
  replan/false-alarm wiring is right. `every_k=1` replans after nearly every action. Cycle
  stops are 0 under both (the monitor's exit comes first).
- **Oracle success +0.03 / −0.04: no LARGE effect at n = 100. NOT "replanning doesn't
  help".** At 100 episodes the SE of a success rate is ~0.05 (~0.07 for a difference), and
  the project's floor at 100 pairs is 0.094, so a real gain of 0.05–0.10 would be invisible.
  These runs are wiring checks. The effect question is T9's: full 1,000-pair test set, all
  4 T0 checkpoints, judged on SGF/PER (the axes T0 measured as 10–100× above seed noise).
  (Oracle = diagnostic; not a T9 row.)
- `every_k=1` hurts the deterministic pass (0.54 → 0.40) and triples SGF.
- **Fix: replans vs SGF covered different episodes.** SGF ("num decoder generations") only
  counts finished episodes (`not truncation`), while replans and false alarms counted all
  episodes, including 75-step failures. So `every_k` showed 55 replans against 29
  generations. Added `mean_replans_per_finished_episode` and
  `mean_false_alarms_per_finished_episode`, on the same episodes as SGF, so replans ≤
  generations. The all-episode versions are kept. Same logging places.

## T8 first run: `embedding_a` with the plan's default guards

`astral-salad-154`, 100 test pairs, m = this checkpoint's m1, warmup 2, debounce 2. Jobs
25820821 (noise 0) / 25820822 (noise 0.25). Stochastic pass:

| | noise 0 | noise 0.25 |
|---|---|---|
| slips/ep | 0.0 | 8.85 |
| replans/ep (all / finished) | 0.42 / 0.23 | **0.21 / 0.10** |
| false alarms/ep (all / finished) | 0.42 / 0.23 | 0.13 / 0.067 (62% of replans) |
| success | 0.60 | 0.62 (off: 0.60) |
| PER | 0.387 | 0.327 |

- Runs end to end. T8's done-when is **half met**: rarely fires without noise (✓), but it does
  **not** fire more under noise (0.21/ep against ~9 slips/ep), nor mostly after slips (62%
  false alarms) (✗).
- **Structural cause: the guards leave no window on short plans.** Mean plan ≈ 3.3 actions,
  and the monitor never fires after the last one. Warm-up 2 means no firing before action 3;
  debounce 2 means the condition must also hold after action 2. So only plans of ≥ 4 actions
  can be cut, and only after action 3. Plan doc §4.4's guards assume longer plans.
- For T9: its guard grid (warmup 0/2 × debounce 1/2) includes **warmup 0 / debounce 1**,
  the only setting with a real window (it can fire after action 1 or 2). That's where the
  signal's quality (T7b: AUC ≈ 0.5) will show, as false alarms.
- 100 pairs, one checkpoint: a check, not a result.
- **Plan length on the 6 checkpoints** (T6 fit logs, noise-free rollouts, complete plans):
  mean **3.12–3.45**, min 1, max 8–9. The decoder can emit up to 10 actions (from random z
  it averages 6.7 ± 2.7, `EVIDENCE.md` §11.3), but the trained actors choose ~3. So the
  "no window for the default guards" finding holds for these maps and levels 1–14.
  - Open: plan length at levels 20–30 (the paper's range). `EVIDENCE.md` §11.9 cites
    "levels-20–30 figures in §11.3", but §11.3 has none (a dangling reference). The frozen
    GPT levels 20–30 run (RESULTS Table 7) has it in its log.
  - Open: the share of plans with ≥ 4 actions (the only ones the default guards can cut),
    from `slip_check/steps.csv` (`plan_len`).
- **Prediction recorded under T10** (user, from the other session's reading of §12.1):
  plan length rises when **training** with a working monitor; about unchanged at
  evaluation time (T9, frozen actor). It's a hypothesis (actor keeps plans short for safety
  under noise), with alternatives noted; the `min_lengths_per_head` claim is still to
  verify. Coordination: the other session should not use §12.3 (reserved for T9); suggest
  §12.1b.

## T9: eval-time closed loop on the T0 checkpoints

- `sbatch/r1_eval_monitor.sbatch <map> <run_name>`: one GPU job per T0 checkpoint, **10
  arms** run in sequence through `eval_checkpoint.py`, full **1,000-pair** test set, noise
  0.25. The arms:
  - `open_loop` (must match T0 within noise);
  - `every_k1` (replan every action, the reference);
  - `embA_m{1,2}_w{0,2}_d{1,2}`: margin m1 or 2·m1 (m1 read from the checkpoint's
    `bfs_check/summary.txt`) × warm-up 0/2 × debounce 1/2.
- No oracle arm (decision). Prerequisites are checked at start (actor, critic,
  `target_head.pt`, T7 summary); the job exits with an error if one is missing.
- The log has one `=== ARM ... ===` block per arm, then an **R1 SUMMARY** table (stochastic
  pass): ASR, SGF, PER, plan length, replans and false alarms per finished episode, slips.
  The parser was dry-run on a fake log.
- Judge on SGF / PER; ASR as "not degraded"; a map's two seeds always as a pair. → `EVIDENCE.md`
  §12.3.
- Known cost: `eval_test_dataset` records videos for the test eval (hardcoded), so each arm
  also writes videos. Accepted; not worth a code change.
- **First submission (25823178–81) hit the GPU-utilisation watchdog.** The evaluation ran on
  CPU inside GPU jobs (no `--cuda`). After ~2.2 h at 0% GPU the cluster warned that the
  jobs would be cancelled. Earlier GPU jobs were short enough to finish first; T0's training
  uses `--cuda` and was never flagged.
  - Fix: `BASE` now passes `--cuda --decoder_use_cuda_graph` (as T0's training does).
    `embedding_a` follows the eval device.
  - New optional 3rd argument: a comma-separated list of arms to run, so a cancelled job
    can be finished without redoing arms already completed (unknown names are rejected).
    Completed arms' numbers are taken from the first submission's logs; CPU vs GPU
    floating-point differences are negligible next to the unseeded eval noise.
- **Resubmission with `--cuda` (25832196–99) crashed at once in every arm**: `RuntimeError:
  Deterministic behavior was enabled ... CuBLAS ... set CUBLAS_WORKSPACE_CONFIG`.
  `eval_checkpoint.py` keeps `torch_deterministic=True`. On CPU that's harmless; on CUDA it
  requires that variable. (Training sbatch files pass `--no-torch_deterministic`, so they
  never hit it.) The `TypeError: 'NoneType'` that follows is the knock-on.
  - Fix: `export CUBLAS_WORKSPACE_CONFIG=:4096:8` in `r1_eval_monitor.sbatch`. Keeping
    determinism on (rather than `--no-torch_deterministic`) keeps the remaining arms'
    settings identical to the arms already run on CPU.
- **Finished (25832652–55, GPU, 0 tracebacks, 0.14–1.43 h).** All 40 arms present.
  Result in `EVIDENCE.md` §12.3: open loop reproduces T0; `embedding_a` gives no measurable
  change (ASR Δ +0.004 mean, false-alarm share at/above chance); `every_k1` *lowers* ASR on
  all four checkpoints (−0.05 mean); plan length unchanged.
- Chance for the false-alarm share is calibrated from `every_k1` (cut after 1 action:
  FA share 0.816 = P(no slip in one step)), giving ≈ 0.816ⁿ after n actions. The cycle stop
  makes this a lower bound, so the claim is only "no better than chance".
- **Added an opt-in `oracle_w0_d1` arm** (3rd argument only; not in the default 10). It's
  the one-time oracle comparison the user allowed: it tests whether a correct detector would
  help at eval time, which decides between "improve the signal" and "go to T10". Diagnostic,
  not a baseline.
- The flag-off verdict lines weren't in the `tail -n 6` (the script ends with `tail` of both
  logs). Read with `grep -A3 "compared lines"`.
- **Flag-off 25819507: IDENTICAL** (421 compared lines), `11f00f7` vs `8ad997d`: T5/T4/T6/T7
  code changes nothing with the flags off. 25823182 (B = `7af2ac7`, T1+T3+T8) still pending.
- Oracle arm submitted: 25838063–66 (`oracle_w0_d1`, one per T0 checkpoint).
- **Oracle arm done (25838063–66):** 0 false alarms (wiring OK); ASR +0.008 mean over open
  loop, SGF +1.8. A perfect slip detector doesn't help at eval time, so improving the signal
  can't rescue T9. `EVIDENCE.md` §12.3. Flag-off 25823182 still had no verdict line.

## T10: train with the monitor (T3 part B first)

- **Decision (user, 2026-12-23):** train once with the oracle (upper bound, diagnostic) and
  once with `embedding_a`. Order: T10a/b (hook + buffer fix) → oracle runs → T10d (online
  head) → embedding runs. Sub-tasks in `PHASE1_TASKS.md` T10.
- **T10a, hook:** same `--replan_monitor` flag as eval, so a run's evals use the monitor it
  trained with. `plan_cut` is set right after the step (only if the episode didn't end); the
  rest of that iteration (pushes, updates, logging) runs unchanged, then the action loop's
  condition stops the plan. Slips per step reuse `count_slips` (one call, stored in
  `step_slips`). New chart `charts/episodic_replans` (monitor on only). No print line changed.
- **T10b, buffer:** helpers `cut_plan_actions` (slice + EOS pad) and `sub_plan_embedding`
  (the inline sub-sequence latent code, as a function, used only by the new path; the old
  inline copies are untouched to keep flag-off identical).
  - Full push of a cut plan → executed prefix + its latent. Skipped if the end-point push
    stored the same prefix on the cut step (it would be an exact duplicate).
  - Start-point sub-sequences of a cut plan → `[start:n_exec]`.
  - Not changed: episode-ends-mid-plan still stores the whole plan (`main`'s behaviour).
- `train()` raises `NotImplementedError` for `embedding_a` until the online head (T10d).
- Check: `checks/check_t3b_buffer.py` (two 800-step runs, no updates; every_k=3 → no push
  > 3 actions; control off → some push > 3). *(First version; its step counts and its rule
  were both fixed later, see below. Final version: 7 checks, passed.)*
- T10a/b committed by the user as `e8a1104`; buffer check submitted (25838763).
- **T10c: `sbatch/r2_train_monitor.sbatch <map> <oracle|embedding>`** = T0's exact command
  (`r0_openloop_noise.sbatch`) + monitor flags; `embedding` exits with an error until T10d.
  Oracle guards w0/d1, margin 0. The run's own final test is "trained with, evaluated with";
  the monitor-off re-test is T10f. Submit each cell twice (seeds).
- **T10d, online target head** (`generative/replanning/online_head.py`):
  - `OnlineTargetHead.update` = one Adam step on the replay batch the critic already
    sampled (no extra `rb.sample`, so no extra RNG draw). Input: decoder hidden at the
    plan's last action + φ(s); target φ(s_end), stop-gradient; head `hidden+start`.
  - **z = VAE encoder mean of the plan's actions** (not the actor's z): the buffer doesn't
    keep the actor's z for sub-sequences, and exploration plans have none. Same z at plan
    start, so training and use match.
  - **Margin in m1 units**: m1 = EMA (0.01) of one-step ‖φ(s')−φ(s)‖ over the batch's
    1-action transitions; the signal is d/m1 (m1 fixed per plan). `--replan_margin 1` = one
    step.
  - Silent (signal 0) until 2,000 head updates (`--target_head_warmup_updates`).
  - `monitor.ONLINE["head"]`: `make_monitor` builds embedding_a on the online head when
    `--target_head_path` is empty, so the run's own evals use it too. Training with a path
    is rejected (a fixed head can't follow a training actor).
  - New flags `--target_head_lr` (1e-3), `--target_head_warmup_updates` (2000); charts
    `target_head_loss`, `target_head_m1`; saves `runs/<run>/target_head_online.pt`.
  - Caveat: the run's final test pairs the best actor with the final head → T10f refits a
    head per checkpoint with `fit_target_head.py`.
  - `r2_train_monitor.sbatch embedding` enabled: w0/d1, margin 1·m1.
  - Check: `checks/check_t10d_online_head.py` (loss drops, m1 > 0, never fires before
    ready, fires after, head saved).
- check_t3b first run (25838763) crashed in Config: total_steps_e (1000) > total_timesteps
  (800). Fixed: 1,000 steps (updates start only after learning_starts = 1000, so still none).
  The T10d check's settings (1500 / 300 / 300) already satisfy the rule.
- check_t3b second run crashed at the end of training: `runs/check_t3b_off` didn't exist
  (the `__main__` SummaryWriter creates `runs/<run>/`; the checks wrote to a temp dir). The
  monitor-off run had trained through. Both checks now open their writer at `runs/<run>`.
- Checks' third run (25839116/17): both trained through, then crashed in the final test eval
  with `NameError: run_name` -- `eval_test_dataset` reads `run_name` as a module global that
  only `__main__` sets (`eval_checkpoint.py` sets `gps.run_name` for the same reason). Fixed
  in the checks, not in the training script (flag-off identity).
- **Flag-off 25823182: IDENTICAL** (422 lines), `11f00f7` vs `7af2ac7` -- T1, T3, T8 change
  nothing with the flags off. T10a/b/d code (`e8a1104`+) not yet flag-off checked.
- **T10e submitted 2026-12-29**, to save a day, in parallel with the checks (training had
  already run end-to-end in the check harness): oracle 26194771-74, embedding 26194775-78.
  Checks 26194769 (buffer) / 26194770 (T10d). Rule: buffer check fails → cancel all 8;
  T10d check fails → cancel the embedding 4.
- **check_t3b 26194716: 4/5.** every_k=3 fired 451 times and 324 pushes held exactly 3
  actions, but some pushes held up to 10. Explanation (to verify): plans that **end the
  episode** before action 3 are never cut, and the existing code stores the whole plan --
  `main`'s known behaviour, left as is (T10 "Known, left as is"). The check's "<= 3" rule
  ignored that case; the check was wrong, not (as far as we know) the code.
  - Check rewritten to test the actual rule: every push records how many actions of its plan
    had run and whether the plan ended the episode (via `count_slips`, called once per step,
    and the exploration call, once per plan). Pushes from non-ending plans must hold <= the
    actions that ran; pushes from ending plans are counted separately and must exist
    (shows the detector catches un-run actions). 7 checks now.
  - The 8 T10 runs keep running: the failure is the known case, and the rewritten check
    confirms or refutes that within ~10 minutes.
- **T10d check 26194770: 7/7.** 1,201 head updates, loss 0.0023 → 0.0005, m1 = 0.084,
  0 fires before the head was ready, 826 after (margin 0). The embedding runs stay.
- Buffer check rerun moved to the CPU partition (26195131): the GPU slots were held by the
  training runs, and the check doesn't need a GPU.
- **GPU cap = 2 per user**, from the `gpu-part` partition QOS (`MaxTRESPU gres/gpu=2`), not
  3 (earlier note) or 5 (CLAUDE.md). 8 runs × ~7.5 h at 2 → ~30 h.
- **Buffer check 26195131: 7/7.** Explanation confirmed: outside episode-ending plans, 0 of
  1,955 pushes store an un-run action and none holds > 3; 316 cut plans stored with exactly
  3 actions (437 cuts). The over-long pushes are all from plans that ended the episode (21
  per run, monitor off and on alike) -- `main`'s known behaviour. All T10 runs stay.
- **T10f: `sbatch/r3_eval_trained.sbatch <map> <run> <oracle|embedding> [arms]`.** Arms:
  open_loop (policy effect vs T0), oracle_w0_d1, and for embedding runs embA_refit +
  embA_final. Guards/margin as in training (w0/d1, 1·m1).
  - `fit_target_head.py --z_source encoder`: z = VAE encoder mean (as T10d), `hidden+start`
    only, m1 = mean one-step ‖Δφ‖ over the collected steps (`collect` now also records
    consecutive step observations; bfs_check/slip_check ignore the extra keys). Saves
    `target_head_refit.pt` with meta `online_style`, `m1`. Default (`actor`) unchanged.
  - `eval_checkpoint.py --online_head_path`: loads an online-style head into
    `monitor.ONLINE`, so embedding_a uses the training signal (encoder z, d/m1).
  - Refit collects at noise 0.25 (matches what the online head learned from), unlike T6's
    noise-free default.
- **T10f trimmed (user).** Two arms repeated what the training run's own final test already
  measures: `oracle_w0_d1` on oracle runs, and `embA_final` on embedding runs (best actor +
  final online head). Defaults now: oracle runs → `open_loop`; embedding runs → `open_loop`,
  `embA_refit`, `oracle_w0_d1`. The two dropped arms stay available through the 4th argument.
- **Docs cleaned for outside readers (2026-12-29).** `EVIDENCE.md` §12.0 (one-page state of
  Phase 1, with a findings table) and §12.4 (T10 design and status) added; the stale §12.2b
  "next diagnostic" note replaced with what the oracle-target smoke run showed.
  `PHASE1_TASKS.md`: one-paragraph summary above the status table, stale rows updated (T3,
  T7b, flag-off, T10), T10's original "Do." marked superseded, the oracle note lists its two
  approved exceptions. In this log, entries that were later resolved are marked as such.
- **Partial results before the meeting (2026-12-30, 09:30).** Queue reordered so one map is
  complete first: embedding `room_v1` (26194775/76) ahead of oracle `obstacles` (26194773/74),
  via `scontrol update ... Nice=` -- which had **no effect** (all priorities stayed 170), so
  73/74 are **held** instead (`scontrol hold`). They must be released (`scontrol release
  26194773 26194774`) once 75/76 have started.
- `r3_eval_trained.sbatch` drops `--cuda` when no GPU is allocated; new
  `sbatch/r3_eval_trained_cpu.sbatch` runs it on the CPU partition (same args, same log name),
  so T10f doesn't take GPU slots from training.
- **Run names:** oracle `room_v1` = `avid-sun-157` (26194771), `spring-elevator-158`
  (26194772).
- **Training is slower than T0:** ~50k steps in 40 min (~1,250 steps/min), so ~13 h per run
  instead of T0's 6.8 h. Likely the extra plans from replanning (+16% generations for the
  oracle in T9), possibly the node; not established. Revised: oracle `room_v1` ~23:30
  2026-12-29; embedding `room_v1` ~12:30 2026-12-30 (after the meeting); the rest later.
- An early T10f submission (26197423/24) was cancelled before running: training was at 50k
  steps, so it would have tested an early best-on-validation checkpoint.
- **Flag-off 26195703: IDENTICAL** (421 lines), `~/gps-ref` (`11f00f7`) vs the T10 code: the
  training hook, buffer fix and online head change nothing with the flags off. All flag-off
  checks done.
- **Speed correction:** the ~13 h estimate came from the first 40 min only. At 5 h 23 min the
  oracle runs were at 740k / 777k steps (~2,440 steps/min since), so they finish ~17:30-18:00
  2026-12-29 (~7.5 h, like T0). Embedding `room_v1` then ~01:30-02:00 2026-12-30, before the
  meeting. A CPU watcher job (26197791) releases the held 73/74 once 75/76 run.
- **Oracle `room_v1` training done** (26194771 7.02 h, 26194772 6.92 h; 0 tracebacks; best val
  755k / 420k). Own test (oracle on): ASR 0.730 / 0.666, SGF 12.40 / 12.86, PER .373 / .364,
  plan length 3.36 / 3.30, FA 0. → `EVIDENCE.md` §12.4.
- **T10f bug (mine):** the dependent eval jobs read the run name with `grep -m1 -o`, but the
  log line holds the path twice, so the name came out doubled and r3 found no run folder
  (26214199/200 exited at once). Fixed with `| head -1`; the 6 pending jobs resubmitted as
  26221959-63, 65 (deps 73-78). The two oracle `room_v1` evals submitted directly (their
  training had ended, and Slurm rejects dependencies on purged jobs): 26222055/57.
- **T10f oracle `room_v1` (26222055/57, CPU, 7-9 min each):** monitor OFF, the oracle-trained
  policies score ASR 0.726 / 0.662 (≈ their oracle-on 0.730 / 0.666), SGF 10.92 / 10.87, PER
  .355 / .358, plan length 3.36 / 3.31; T0 open loop 0.576 / 0.632. The gain is in the policy,
  not in test-time replanning. → `EVIDENCE.md` §12.4.
- **Plan length at levels 20–30 (the open item from T8), from existing logs:** frozen GPT
  1,192 3.96 (24465044, ASR 0.616), end-to-end GPT 3.0 (24465283), GPT 3.30 (24465285), MLP
  1.1–2.5 (24465045/284, 25018624, 25584076/77); all `room_v1`, noise 0. Plans barely grow
  with path length, so a levels-20–30 T9 isn't worth the GPU time. Proposed instead: a
  2-turn pretraining corpus (`transitions_left=2`) to get longer plans. → `EVIDENCE.md` §12.0.
- **T10 complete (all 8 runs + T10f, pasted 2027-01-02).** 0 tracebacks; none cut short.
  Embedding runs 16.3–17.0 h (online-head loops), oracle 6.9–7.0 h.
  - Monitor off at test: oracle-trained ASR 0.726 / 0.662 (`room_v1`, T0 0.576 / 0.632) and
    0.702 / 0.653 (`obstacles_25p`, T0 0.555 / 0.600); SGF lower on all 4. Embedding-trained
    0.669 / 0.576 and 0.500 / 0.543: no gain.
  - Replanning at test (own monitor, refit head, oracle diagnostic): within ±0.03 everywhere.
  - Option A false-alarm share 0.72–0.77 (chance). Plan length: oracle +0.02 / +0.11,
    embedding −0.10 / −0.03.
  - **Decision: read as "slip detection is the bottleneck", confound stated** (Option A cuts
    ~3× less often). Proposed next: random-cut control at p ≈ 0.18 (`PHASE1_TASKS.md`
    "Later"). Not run. → `EVIDENCE.md` §12.0, §12.4.
