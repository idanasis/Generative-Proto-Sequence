# Phase 1 — end-state monitor on the grids: task list

Source of truth for the design: the plan doc, section 4 ("Replanning trigger: end-state
monitor"), subsections 4.1–4.4. This file turns 4.4 (Phase 1) into small, ordered tasks.
Code references are against `main` at `11f00f7`.

**Phase 1 in one paragraph.** After every executed action, compare where the agent actually
is with where the current plan was supposed to end, and replan when that distance has grown
past a fixed margin. The "where it should end" is the **target**, predicted by a small head on
the decoder (Option A). "Where it is" is the actor's own embedding of the current state
(Option A). Distance is plain Euclidean distance between the two, checked once against BFS
steps on the grid. Phase 2 (adaptive threshold, then Atari) and Option B (world model) are
out of scope here.

## Ground rules (from CLAUDE.md — apply to every task)

- Build on the **pretrained + frozen decoder**, shape **1 layer / 2 heads / 8 embd (1,192
  params)**. Not the end-to-end default.
- **`actor_learning_rate` 1e-4**, matching T0's checkpoints (`EVIDENCE.md` §12.1 gives the
  reasons: 1e-3 reverses sign at levels 1–14, and the noise-0 references are at 1e-4).
  This supersedes the 1e-3 written here originally. Anything compared against T0 must use
  T0's rate.
- Every new behaviour behind a **default-off flag**. With the flag off, a run must be
  bit-identical to `main` (check with a short seeded run, compare logged returns).
- **Two seeds per config** at 100 pairs; `--no-torch_deterministic` for independent seeds.
- **1M steps** minimum for any training run. Pin `--gpus=gtx_1080:1`.
- New sbatch files go in `sbatch/` as an `r*` family (r = replanning), each documenting its
  hypothesis and how to read the result, in the style of `j1_gpt_map.sbatch`.
- Record results in `EVIDENCE.md` as a new §12 when a task produces numbers.

## Dependency order

```
T0 ─────────────────────────────────────────┐
T1 ──────┐                                   │
T3 ──────┼─ T8 ─ T9 (eval-time closed loop) ─ T10 (train with monitor) ─ T11 (write-up)
T4 ──┐   │   ▲
T5 ─ T6 ─┴ T7┘
```

T1, T3, T4, T5 can start in parallel. T0 is cluster time only and should start first.
There is no T2: slip counting is part of T1.

## Status

Updated as tasks move. The working order is in the Developer notes at the end. What was
added and decided along the way is logged in
[`closed-loop-integration.md`](closed-loop-integration.md).

**In one paragraph (updated 2027-01-02).** T0–T10 are done. Option A's target head works (T6), but
distance in the actor's embedding doesn't count grid steps (T7) and no embedding signal
detects slips (T7b). At test time, replanning doesn't help a policy trained open loop — not
with the monitor, not every step, and not even with a perfect slip detector (T9). T10 —
training *with* replanning — gives a better policy with a perfect slip detector (oracle:
ASR +0.09 / +0.10 on both maps, all 4 seeds, even with the monitor off at test, fewer plan
generations) and nothing with Option A's signal. Plan length barely moves (prediction not
supported). Open confound: Option A also cuts ~3× less often, so a random-cut control at the
oracle's rate is the next experiment. Full summary with numbers:
`EVIDENCE.md` §12.0.

| task | status | where it stands |
|---|---|---|
| T0 Reference runs (open loop, noise) | **done** (other session, on `main`) | Noise 0.25, lr 1e-4. Checkpoints `astral-salad-154`, `still-glitter-156` (`room_v1`), `divine-leaf-153`, `genial-armadillo-155` (`obstacles_25p`). `EVIDENCE.md` §12.1 on `main` |
| T6 + T7 on T0 checkpoints | **done** | Head 0.60–0.68× the baseline's error on all 4. φ ρ (≤ 5 steps) 0.15–0.20, same as dev. `EVIDENCE.md` §12.2 |
| T7 sweep (options 1+2) | **round 2: borderline pass** | **`h1pre_512` z-cosine**, chosen on dev (0.70 / 0.65), confirmed on T0: ρ (≤ 5) **0.69–0.72**. Caveats: z-stats peeked (re-measure with fixed stats); likely grid-specific (rides on the coordinate encoding). §12.2 |
| **T7b Choose the monitor signal** (not in the original list) | **done: no embedding signal detects slips** (row below). T8 went ahead with the plan's φ, by decision (the main goal is the plan doc's Phase 1 as written) | Added because T7 failed: cheap signals tested before the plan's temporal-distance term (doc §4.3). Sweep rounds 1–2 (above) + slip-detection check (below) |
| Slip-detection check (route 1, part of T7b) | **done: no embedding signal detects slips** | AUC 0.48–0.58 for every embedding, **including exact coordinates** → the embedding isn't the bottleneck; the target/rule is. Best: `revisits` 0.64–0.68. Critic surprise at chance. `EVIDENCE.md` §12.2b. Oracle-target diagnostic: smoke run only (`@end*` AUC 0.73–0.88 → the target head is a large part of the problem), full run not done |
| Setup: flag-off check | **done: reproduces exactly** at noise 0 on one node (25788465). **T5/T4/T6/T7 code (`8ad997d`) vs `11f00f7`: IDENTICAL** (25819507, 421 lines). **T1+T3+T8 (`7af2ac7`): IDENTICAL** (25823182, 422 lines). Only timing lines differed; the filter now ignores them. **T1/T3 unblocked** | Eval envs reset **unseeded**, so under noise each eval differs and training diverges after the first eval (same node: step 5019). Across nodes there's also CPU floating-point drift. Fix: `r_flagoff_check.sbatch` at **noise 0**, on one node. **T10 code: IDENTICAL** (26195703, 421 lines) |
| T5 `Actor.embed()` | **done** | `checks/check_t5_embed.py` 9/9 on the cluster (`f77142a`) |
| T4 BFS step distances | **done** | `checks/check_t4_grid_bfs.py` 9/9 on the cluster (`8842476`) |
| T6 Target head | **done (dev checkpoints)**: `room_v1` passes; `obstacles_25p` passes on MSE only | Held-out MSE 0.53× / 0.63× the φ(s₀) baseline; `hidden+start` kept on both. `EVIDENCE.md` §12.2. Heads in `runs/<dev run>/target_head.pt`. `checks/check_t6_target_head.py` 12/12 (`5658931`) |
| T7 BFS check (decision point) | **done: gate FAILS on both maps** (25677196 / 25677197) | Spearman (≤ 5 steps) **0.20** `room_v1`, **0.16** `obstacles_25p`, against ≥ 0.7. One step ≈ half the distance range, and target error ≈ 1.1–1.2 × m1. Per the rule: temporal-distance task (doc 4.3) before T8. **Decision: try minimal changes first**: `bfs_check.py --sweep` (every actor layer × euclid/cosine). `EVIDENCE.md` §12.2 |
| T1 `slipped` flag + counts | **done**, flag-off IDENTICAL (25823182): check 15/15; end-to-end eval slips 8.8–9.2/ep at noise 0.25, 0.0 at noise 0 | Env info `slipped`/`intended_action`/`actual_action`, no RNG draw; eval slips and cycle stops per episode, training `charts/episodic_slips`. `checks/check_t1_slipped.py`. New log lines only |
| T3 Monitor scaffold | **done** | Part A (eval loop): `monitor.py` with pluggable signals (`every_k`, `oracle_slip`, `revisits`; T8 registers learned ones), guards, replan/false-alarm counts; logic check 19/19; end-to-end oracle false alarms = 0. Part B (training loop + both buffer fixes) = T10a/T10b, buffer check 7/7 |
| T8 `embedding_a` monitor | **runs; done-when half met** (100-pair check): with the plan's guards (warm-up 2, debounce 2) it barely fires (0.21/ep under noise vs ~9 slips), because ~3.3-action plans leave no window. T9's warm-up 0 / debounce 1 cell is the real test | Option A signal in T3's scaffold: d = ‖φ(s) − ĝ‖, ĝ from the T6 head; `--replan_monitor embedding_a --target_head_path ... --replan_margin m1` |
| T9 Eval-time closed loop | **done: no gain** (25823178–81 + 25832652–55, 4 ckpts × 10 arms, 1,000 pairs) | Open loop reproduces T0. **embedding_a: ASR Δ +0.004 mean over 32 cells (noise), SGF +≈1 per replan, PER flat, false-alarm share ≥ chance** → no slip detection. **every_k1 lowers ASR on all 4 (−0.05 mean)**, SGF ×2.6. Plan length unchanged (as predicted). `EVIDENCE.md` §12.3. **Oracle arm (perfect slip detector, diagnostic): ASR +0.008 mean, FA 0, SGF +1.8 → no detector can help at eval time on these checkpoints** (25838063–66) |
| T10 Train with monitor | **done** (8 runs + 8 T10f evals, finished by 2026-12-31): **oracle-trained policy better, embedding-trained not.** Monitor off at test: oracle-trained ASR 0.726 / 0.662 vs T0 0.576 / 0.632 (`room_v1`), 0.702 / 0.653 vs 0.555 / 0.600 (`obstacles_25p`), SGF lower on all 4; embedding-trained 0.669 / 0.576 and 0.500 / 0.543 (no gain). Replanning at test: ±0.03 on every trained policy. Option A false alarms 72–77% (chance). Plan length +0.02 / +0.11 (oracle): prediction not supported. Confound: Option A cuts ~3× less often → random-cut control proposed | Runs: oracle 26194771–74, embedding_a 26194775–78; T10f 26222055/57, 26221959–63, 65. Oracle runs ~6.9 h, embedding ~16.5 h (online-head Python loops; vectorising is pending, speed only). T10a/b + T10d checks 7/7, 7/7; flag-off IDENTICAL (26195703). → `EVIDENCE.md` §12.4 |
| T11 Write-up | not started; unblocked | T10f done. Decide first whether the random-cut control (`EVIDENCE.md` §12.4) goes in before the write-up |

---

## T0 — Reference runs: open loop, with noise

**Goal.** The baseline every Phase 1 number is compared against, and the checkpoints the
monitor will be evaluated on (T9).

**Check first.** Nothing in `RESULTS.md` / `EVIDENCE.md` matches: the closest cells (frozen
1/2/8 on `room_v1` and `obstacles_25p`, §11.9) ran at `actor_lr` 1e-4 and without noise, and
no run in the repo has used noise at all. Before submitting, check what is still running on
`main`. Two ways to keep T0 small:
- the **minimum** is the noise-0.1 arm only (4 runs); the noise-0 arm is context, not needed
  for the open-loop vs monitor comparison;
- the existing lr-1e-4 checkpoints (jobs 24545029/31, 24659562/64) are good enough as
  **development models** for T5–T8 while the T0 runs train.

`sbatch/r0_openloop_noise.sbatch` is now on `main`. Its example uses noise 0.25, the paper's
random-action level, rather than the 0.1 in step 3 below.

**Do.**
1. If `generative/models/dense_autoencoder/gptVAE_l1_h2_e8_in10_lat16_var1_ep5000_seed42.pt`
   does not exist on the cluster, pretrain it:
   `sbatch sbatch/p1_pretrain_decoder.sbatch 5000 1 2 8`.
2. Add noise to the run configuration. `random_action_prob` already exists in `Config`
   (`gps_simplegrid_levels.py:131`) and reaches the env through `make_env` (`:346`), but
   `j1_gpt_map.sbatch` cannot pass it. Create `sbatch/r0_openloop_noise.sbatch` (copy of
   `j1` with the positional chain fixed to: frozen pretrained 1/2/8 checkpoint, levels 1–14,
   `actor_lr 1e-3`, 1M steps, 100 pairs) taking `<map> <random_action_prob>`.
3. Submit, two seeds each:
   - maps: `16x16_room_v1`, `16x16_obstacles_v1_25p`
   - `random_action_prob`: 0 and 0.1 (noise is on in train, val and test envs alike)

**Done when.** 8 runs finished; test ASR / SGF / PER recorded in a table in `EVIDENCE.md` §12.1;
checkpoint directories noted (`runs/<run_name>/`). If 0.1 noise costs less than ~0.03 ASR on
both maps, also submit 0.2 — replanning needs headroom to show anything.

---

## T1 — `slipped` flag in the environment, counted in the logs

**Goal.** Ground truth for "a deviation happened", needed to count false alarms (doc 4.4,
Test bullet).

**Where.** `gym_simplegrid/envs/simple_grid_levels.py`: `step()` (`:452`),
`_apply_stochastic_action()` (`:409`), `get_info()` (`:636`).

**Do.** In `step()`, compute where the **intended** action would have moved the agent and
where it actually ended. Return in the info dict:
- `slipped`: `True` if the actual position differs from the intended position (so a random
  action that happens to equal the intended one is **not** a slip);
- `intended_action`, `actual_action` (ints).

Keep `get_info()`'s existing `agent_xy` key unchanged.

**Done when.** A quick check script (run once, output noted in the commit) shows: with all noise at 0,
`slipped` is always `False`; with `random_action_prob=1.0` on an open map, the slip rate over
10k steps is between 0.5 and 0.8 (3 of 4 random actions differ from the intended one, a bit
less where both moves hit a wall); `agent_xy` behaviour is unchanged.

**Then count them.** Where plans are executed — the training loop's per-action `while` loop
at `gps_simplegrid_levels.py:1882`, and for evaluation the per-action loop in
`ActionGen.get_reward_per_sequence` (`generative/models/dense_autoencoder/decoder_utils.py:294`,
called from `eval_model` at `gps_simplegrid_levels.py:603`) — read `infos["slipped"]` after
each `envs.step`, accumulate per episode, and log `mean_slips_per_episode` next to the
existing test metrics (where `mean_num_decoder_generations` is logged, and in the
`wandb.run.summary` mirror). A noisy eval logs a non-zero value, a noise-free one logs 0, and
no other metric changes.

---

## T3 — Monitor scaffold: early exit from a plan, flag-off identical

**Goal.** The plumbing that lets a plan stop early and replan from the current state, with
the guards, before any real signal exists.

**Do.**
1. New module `generative/replanning/monitor.py` with a class `ReplanMonitor`:
   - `start(plan_actions, obs0)` at plan start;
   - `should_replan(obs_t, step_idx) -> bool` after each executed action;
   - the three guards from the doc, each a config value:
     - **warm-up**: never fire during the first `replan_warmup` steps of a plan (default 2);
     - **margin**: fire only if `d_t > d_0 + replan_margin` (the distance itself comes later,
       in T8);
     - **debounce**: fire only if the condition held on `replan_debounce` consecutive steps
       (default 2).
2. Config: `replan_monitor: str = "off"` plus `replan_warmup`, `replan_margin`,
   `replan_debounce`. Add a test-only mode `"every_k"` that fires after exactly k steps, to
   exercise the plumbing.
3. Hook it into both execution loops (the two locations in T1): when `should_replan` returns
   `True`, stop executing the remaining actions. The outer loop then generates a new plan
   from the current observation, as it already does after a finished plan.
   In evaluation, `get_reward_per_sequence` already stops a plan early when it revisits a
   cell (cycle detection, `decoder_utils.py:266`–`:304`). The monitor's exit sits next to
   that rule: count monitor replans separately from cycle stops, so neither inflates the
   other.
4. **Replay buffer correctness.** The full-sequence push at `gps_simplegrid_levels.py:2600`
   stores `action_to_store` (the whole plan) with the end state. When a plan is cut short it
   must store only the **executed prefix**, padded the same way the sub-sequence pushes pad
   (`:1979`). The cut-off actions were never run, so storing them would label the critic
   with a lie.
5. Metrics: `mean_replans_per_episode` (early exits only, not normal plan ends) and
   `mean_false_alarms_per_episode` (early exits where no slip happened since that plan
   started — uses T1).

**Done when.** (a) Flag off: a short seeded run is bit-identical to `main`. (b) `every_k`
with k=1 makes SGF ≈ episode length and `mean_replans_per_episode` > 0; buffer entries for
cut plans contain only executed actions (a short script that inspects the buffer after a
few cut plans).

---

## T4 — BFS step distances on the grid

**Goal.** Exact step distances between cells, for the BFS check (T7). Not used by the monitor
at run time.

**Where.** `SimpleGridEnv.find_path` / `get_path_length` (`simple_grid_levels.py:1010`)
already run BFS for one pair; `precompute_path_lengths` (`simplegrid_dataset.py:33`) loops it
over all pairs.

**Do.** New `generative/replanning/grid_bfs.py` with
`all_pairs_steps(obstacles) -> dict[(xy, xy), int]`: BFS from every free cell, computed once
per map and cached.

**Done when.** Quick check: on a small hand-made map, distances match hand counts; on
`16x16_room_v1`, `all_pairs_steps` agrees with `get_path_length` on 200 random pairs.

---

## T5 — Option A state embedding: `Actor.embed()`

**Goal.** The embedding of the actual state, φ(s), from the actor's own network.

**Where.** `generative/models/actor_cnn.py`, `Actor.forward` (`:161`): CNN → positional
features → `linear_heads`. Default `actor_linear_layers` is `[512, 128, 32]`
(`gps_simplegrid_levels.py:230`).

**Do.** Add `Actor.embed(obs)` returning the activations of head 0's **last hidden layer**
(32-dim with the default layers), in eval mode, under `torch.no_grad()`. Do not use the raw
CNN + positional features: on 16x16 they are ~11k dimensions.

**Done when.** Quick check: output shape `(B, 32)`; calling `embed` does not change `forward`'s output or
any parameter; batch-norm layers are in eval mode inside `embed`.

---

## T6 — Target head (Option A): predict where the plan ends

**Goal.** ĝ: the predicted embedding of the state the plan should end in (doc 4.1).

**Where.** `generative/models/dense_autoencoder/mingpt_decoder.py`: `_forward_trunk`
(`:386`) returns only logits; `forward` (`:310`) is the teacher-forced path.

**Do.**
1. Add a `return_hidden=True` option to `_forward_trunk` / `forward` that also returns the
   trunk output **before** `self.head` (shape `(B, T, n_embd)`).
2. New `generative/replanning/target_head.py`: `TargetHead(n_embd=8, emb_dim=32)` — a
   linear layer from the decoder's hidden state at the plan's **last token** to the
   embedding size (≈ 264 params for 8 → 32). The decoder stays frozen; only the head trains.
   (The doc describes an extra "target" token; reading the last token's hidden state is the
   same idea without needing an 11th position slot in the frozen `pos_emb`.)
3. New script `fit_target_head.py`: load a T0 checkpoint (actor + frozen decoder), roll the
   agent out on the train split, and collect (start obs, executed plan, end obs). Train the
   head with MSE between ĝ and `Actor.embed(end obs)` (stop-gradient on the embedding).
   Save `runs/<run_name>/target_head.pt`.

**Done when.** On a held-out set of rollouts the head's error is clearly below a baseline
that predicts the start state's embedding (ĝ = φ(s₀)); report both numbers. Training takes
minutes, not hours.

---

## T7 — BFS check: does embedding distance count steps?

**Goal.** Doc 4.4, Comparison bullet: check the distance once against BFS. This sets the
margin and decides whether the temporal-distance term is needed.

**Do.** New script `bfs_check.py`, on a T0 checkpoint + T6 head:
- **Does the embedding count steps?** For many pairs of real states (same goal, agent on two
  different free cells), record (a) BFS steps between the two cells (T4) and (b) ‖φ(sᵢ) − φ(sⱼ)‖
  (T5). Report the Spearman correlation and the median embedding distance per BFS step.
- **Is the target accurate?** Over held-out rollouts, report ‖ĝ − φ(s_end)‖ in the same
  units (median, and as a number of "steps" using the per-step median above).
- Write a CSV and a scatter plot.

**Done when.** Numbers in `EVIDENCE.md` §12.2 for both maps, with a recommendation:
- **correlation ≥ ~0.7**: margin `m` = embedding distance of 1–2 steps (from the
  per-step median); proceed to T8;
- **correlation clearly lower**: the distance does not count steps — open a follow-up task
  for the temporal-distance term (doc 4.3) before T9.

---

## T8 — Monitor mode `embedding_a`

**Goal.** The real Phase 1 signal inside T3's scaffold.

**Do.** Add `replan_monitor="embedding_a"`:
- at plan start: ĝ = `TargetHead(decoder hidden at last plan token)` (T6),
  d₀ = ‖φ(s₀) − ĝ‖ (T5);
- after each action: dₜ = ‖φ(sₜ) − ĝ‖; fire per T3's guards with `replan_margin` = m from T7.
- Config `target_head_path` to load T6's weights.

The target is where **this plan** should end, not the episode's goal.

**Done when.** On a noise-free eval of a T0 checkpoint, the monitor rarely fires (report
`mean_replans_per_episode`); on a noisy eval it fires more, and mostly after slips (report
the false-alarm share).

---

## T9 — Eval-time closed loop on the T0 checkpoints

**Goal.** First Phase 1 result, without retraining: does replanning help a policy trained
open loop?

**Do.** Extend `eval_checkpoint.py` to accept the monitor flags. New
`sbatch/r1_eval_monitor.sbatch`. On each T0 checkpoint trained with noise 0.1, evaluate on
the test split with noise 0.1:
- open loop (monitor off) — must reproduce T0's test numbers;
- `embedding_a` with margin m and 2m, warm-up 0 and 2, debounce 1 and 2.

Report per cell: ASR, SGF, PER, `mean_replans_per_episode`, `mean_false_alarms_per_episode`,
`mean_slips_per_episode`. Add the replan-every-step baseline (`every_k` with k=1) as the
most-robust, most-expensive reference.

**Done when.** A table in `EVIDENCE.md` §12.3. The question it answers: at what margin does
ASR rise over open loop, and what does it cost in SGF and false alarms?

---

## T10 — Train with the monitor on

**Goal.** Closed loop during training too, since the buffer then sees cut plans (T3 step 4).

**Why now, and why two monitors (decision 2026-12-23).** T9 showed that no detector, not even
the oracle, helps a policy *trained* open loop (`EVIDENCE.md` §12.3). What's left for closed
loop to change is the policy. Two runs answer it:
- **oracle** (`oracle_slip`): the upper bound. Does training with perfect replanning change
  plan length, SGF or ASR? Diagnostic, not a baseline (the oracle decision stands; this is
  the second, deliberate use, approved by the user).
- **embedding_a**: the real Option A signal. Expected close to random cuts, since it detects
  nothing (T7b, T9).
Reading the pair: oracle helps and embedding doesn't → detection is the bottleneck (work on
the signal / Option B). Neither helps → closed loop doesn't pay in this regime. Both alike
→ the effect is from cutting, not detecting (a random-cut control would then be needed).

**Sub-tasks.**
- **T10a — training-loop hook** (= T3 step 3, training half). `train()` builds
  `train_monitor = make_monitor(cfg, ...)` (None when off). Each plan calls `start`; after
  each action that doesn't end the episode, `should_replan` may set `plan_cut`, which ends
  the plan; the outer loop then plans again. Same flag as eval (`--replan_monitor`), so the
  val/train/test evals of the run use the same monitor. Logs `charts/episodic_replans`.
- **T10b — buffer fix for cut plans** (= T3 step 4, both writes). The full-plan push stores
  only the executed prefix, padded with EOS, with the prefix's own latent; skipped when the
  end-point push already stored that exact prefix on the cut step. The start-point
  sub-sequences slice `[start:n_exec]`. Check: `checks/check_t3b_buffer.py` (every_k=3 →
  no push holds > 3 actions; control run with the monitor off shows the check can fail).
  Then a flag-off check against `~/gps-ref`.
- **T10c — `sbatch/r2_train_monitor.sbatch <map> <monitor>`**: T0's exact config
  (`r0_openloop_noise.sbatch`, noise 0.25, lr 1e-4, 1M steps, 100 pairs) + the monitor.
  Guards w0/d1 (the only setting with a window on ~3-action plans, T8/T9). Two seeds per
  map, `--no-torch_deterministic`.
- **T10d — online target head for embedding_a.** The actor (and φ) change during training,
  so a head fitted once goes stale. Train it online: one MSE step per replay batch, input
  decoder hidden(z, stored actions) + φ(s), target φ(next state), stop-gradient into the
  actor. The margin follows φ's scale: m1 re-estimated from each batch's one-step
  transitions (running average). Until T10d exists, `train()` refuses `embedding_a`.
  *As built* (`generative/replanning/online_head.py`): z = the VAE encoder's **mean** of the
  plan's actions, in training and at plan start alike (buffer entries don't carry the actor's
  z, and exploration plans never had one). Signal = d/m1, so `--replan_margin` is in steps.
  The monitor is silent for the first `--target_head_warmup_updates` (2,000) head updates.
  The run's own evals use the online head with the evaluated actor's φ; the final test
  pairs the *best* actor with the *final* head, so T10f refits a head per checkpoint
  (`fit_target_head.py`) for the authoritative embedding numbers. The head is saved as
  `runs/<run>/target_head_online.pt`.
- **T10e — run**: 4 oracle jobs (after T10a/b checks pass), then 4 embedding_a jobs.
- **T10f — evaluate** each trained checkpoint with its monitor on (the run's own test) and
  off (`eval_checkpoint.py --replan_monitor off`): did training change the *policy*, or only
  the evaluation? Compare with T0 (§12.1) and T9 (§12.3) in `EVIDENCE.md` §12.4: ASR, SGF,
  PER, **plan length** (the prediction below), replans and false alarms.
  *As built:* `sbatch/r3_eval_trained.sbatch <map> <run> <oracle|embedding>`, 1,000 pairs,
  noise 0.25. Only what the training run can't measure itself:
  - oracle runs: `open_loop` (the "with" number is the run's own final test);
  - embedding runs: `open_loop`; `embA_refit` (online-style head refitted on the best actor:
    `fit_target_head.py --z_source encoder`, collected at noise 0.25, m1 = mean one-step φ
    distance; the "with" number); `oracle_w0_d1` (diagnostic).
  `oracle_w0_d1` on oracle runs and `embA_final` (the head training saved) on embedding runs
  repeat the run's own final test, so they run only if named in the 4th argument.
  `eval_checkpoint.py --online_head_path` loads an online-style head.

**Known, left as is:** when an *episode* ends mid-plan (goal or step limit), the existing
code also stores the whole plan, including actions that never ran. That's `main`'s behaviour
in every run so far, and changing it would break the flag-off check. Only monitor cuts are
fixed.

**Do** *(original wording, superseded by the sub-tasks above: noise is 0.25, the head is
trained online, guards w0/d1).* `sbatch/r2_train_monitor.sbatch`: same as T0 with noise 0.1
plus `embedding_a`, using the best margin and guards from T9. The target head is fitted at
the start from the frozen decoder and refitted periodically (or trained online with its MSE
loss on replay batches — pick one, state why in the sbatch header). Two seeds per map.

**Done when.** Test numbers next to T0 and T9 in `EVIDENCE.md` §12.4: does training with the
monitor beat evaluating with it?

**Prediction, recorded 2026-12-23, before any T9/T10 number exists.** Mean plan length (valid
actions per sequence) **rises** when the actor is *trained* with a working monitor, relative to
T0 at the same noise.
- *Why:* the frozen decoder alone emits 6.68 ± 2.70 actions from random z (`EVIDENCE.md`
  §11.3), but the trained actor steers z to ~3.1–3.5. Noise shortens plans further (3.46 →
  3.34 on `room_v1`, 3.35 → 3.18 on `obstacles_25p`; seed spread 0.013–0.026). One reading:
  without mid-plan correction, long open-loop plans are a liability, so the actor buys safety
  with short plans. If a monitor can rescue a plan mid-way, that pressure goes away.
- *Hypothesis, not established.* Other explanations fit the noise-shortening too (how plan
  value is scored, the different states visited under noise). This prediction is its test.
- *Not a T9 prediction.* In T9 the actor is frozen (T0's checkpoint), and the monitor only
  decides when to replan. Expected at evaluation time: plan length **about unchanged**
  (it can shift only through the states visited).
- *Measured on:* plan length, seed spread 0.013–0.026 (`EVIDENCE.md` §12.1, on `main`),
  i.e. much finer than ASR's 0.094 floor.
- *To verify first:* whether `--min_lengths_per_head 4` really pushes plan length up when
  the decoder is frozen. That's claimed in the other session's reading; not checked in the
  code.

---

## T11 — Write-up and Phase 1 gate

**Do.** Summarise §12 in `RESULTS.md` (new table: open loop vs eval-time monitor vs
trained-with-monitor, per map, with seed spreads). State the margin and guards chosen. List
what Phase 2 needs (adaptive threshold; then Atari).

**Done when.** The plan doc's Phase 1 can be marked done with numbers.

---

## Developer notes (2026-12-19, review against `11f00f7`)

Corrections and additions found while checking the tasks against the code. Where a note
conflicts with a task above, the note wins.

**Working order.** The longest chain is T5 → T6 → T7 → T8, and T7 is a decision point: a low
correlation adds the temporal-distance term (doc 4.3) before T8. Do the risky part first:
**T5 → T4 → T6 → T7 (decision) → T1 → T3 → T8 → T9 → T10 → T11.** T1 and T3 edit the same
two execution loops, so do them one after the other, not in parallel. T6 and T7 run on the
lr-1e-4 development checkpoints. Pull them from the cluster first.

**Setup (before any task).**
- No pytest. The repo has never had a test suite and Phase 1 does not add one. "Check" in
  the tasks means a short script run once, with its output noted in the commit message or in
  `EVIDENCE.md` §12. Two checks are not optional, because a silent bug there corrupts
  training: the slip rate (T1) and the cut-plan buffer contents (T3 (b)).
- "Flag off = identical to `main`" (ground rules, T3 (a)) needs something to compare against.
  Before the first code change, run one short seeded run on `main` and save its logged
  returns as the reference. Re-use the same command for every flag-off check.

**Branch.** This branch was cut at `11f00f7`. `sbatch/r0_openloop_noise.sbatch` arrived on
`main` later (`5865eee`, merged in `56aaa2c`). Decision: **don't merge `main` in**. The
Python code is identical, and `r0` is T0's file, which none of the other tasks need.

**Noise level: use the one T0 actually ran.** `r0`'s example uses 0.25 (the paper's level).
T0 step 3, T9 ("noise 0.1") and T10 ("same as T0 with noise 0.1") still say 0.1. Wherever the
tasks say "noise 0.1", read "the noise level of the T0 checkpoints". T9 must evaluate at the
same noise those checkpoints trained at, or the open-loop row won't reproduce T0. Record the
level chosen in `EVIDENCE.md` §12.1.

**The cycle stop already cuts plans, but only in the test eval.** `get_reward_per_sequence`
stops a plan when the intended next cell was already visited during that plan
(`decoder_utils.py:294`–`:305`). This runs only when `visited_positions_stats` is passed, and
that happens only with `verbose_stats=True`. That flag is set in the final test eval
(`eval_with_pretrained_model`, `gps_simplegrid_levels.py:800`, also what `eval_checkpoint.py`
runs). It is off in the val/train evals during training (`:890`) and in training rollouts.
Consequences:
- The "open loop" test numbers (T0, the T9 open-loop row) already include a rule that cuts
  plans short, and under noise it partly reacts to slips: after a slip, the intended move
  from the new cell can land on a visited cell. In T1, also log
  `mean_cycle_stops_per_episode` next to `mean_slips_per_episode`. That shows how much
  closed-loop behaviour the baseline already has, and gives T9 an honest comparison.
- T3's monitor exit has to work in the eval loop whether or not the cycle stop is on. The two
  can't double-count. The monitor checks after an action and the cycle stop checks before
  the next one, so whichever ends the plan first is the only one counted.
- Checkpoints are picked on validation without the cycle stop and tested with it. That
  doesn't change between arms, so the comparison stays fair, but don't compare val and test
  numbers directly.

**T1.**
- Compute the intended position with plain arithmetic (`agent_xy + MOVES[action]`, then the
  same bounds/obstacle check `step()` uses). It **must not** draw from `self.np_random`: one
  extra draw changes every random number after it and breaks the flag-off check.
- `sticky_action_prob` and `is_slippery` also change the action
  (`_apply_stochastic_action`, `:419`–`:448`). `slipped` should cover all three noise sources,
  since it compares positions, not which mechanism fired. Check it with each source on its own.
- Vector envs reset automatically. On the step where an episode ends, the info sits under
  `infos["final_info"]` (see how `gps_simplegrid_levels.py:622` handles it). Read `slipped`
  from there too, or the last step's slip is lost.

**T3 step 4: two buffer writes need fixing, not one.**
- The sub-sequence loop right after the full push (`gps_simplegrid_levels.py:2611`–`:2650`)
  slices `action_to_store[start_index:]`, which also includes actions that were never run.
  For a plan cut after `n_exec` actions, use `action_to_store[start_index:n_exec]` and pad to
  the full length (pad = `len(plan) - (n_exec - start_index)`, not `start_index`). Check
  that `range(1, len(sequence_obs) - 2, ...)` still gives valid start points when
  `sequence_obs` is short.
- The full push stores `actor_proto_plan_emb`, the actor's latent for the **whole** plan.
  When `include_actor_embedding_in_critic_input` is on, a cut plan needs the latent of the
  executed prefix instead: recompute it with `decoder.model.forward(..., get_z=True)` the
  way the sub-sequence path does (`:2633`). Otherwise the critic sees the plan that was
  meant, not the one that ran.
- The buffer check for (b) covers both writes.

**T5.** `embed()` switches the actor to eval mode, so it must restore the previous mode
afterwards (`was_training = self.training; ...; self.train(was_training)`). Otherwise calling
it during training silently freezes batch-norm statistics.

**T6.** The decoder's tokens are 4 actions + EOS (`mingpt_decoder.py:36`), and the pretrained
decoder emits plans of different lengths (mean 3.35–3.47). "The plan's last token" means the
position of the **last executed action** (or the EOS position, so pick one and say which),
looked up per sample. It does not mean the last position of the padded sequence: that would
read padding for every short plan.
At T8 time, a plan cut short by the monitor never gets a new target: ĝ is computed once at
plan start, so that is fine.

**T9.** The open-loop row has to reproduce T0's numbers, so it must run on the T0 checkpoints,
not the development ones. The `eval_checkpoint.py` monitor flags and `r1` can still be built
and tested with `every_k` before T0 finishes.

**Oracle = diagnostic only (decision).** Nothing oracle-based is a T8/T9 baseline or a
reported result: not the plan doc §4.6 "oracle that replans exactly when a slip happens",
not `slip_check.py`'s `@end*` / `@step*`. T9's references are open loop and `every_k=1`.
`--replan_monitor oracle_slip` exists only to test T3's plumbing (false alarms must be 0).
Exceptions, each approved explicitly as a diagnostic: T9's `oracle_w0_d1` arm (would a perfect
detector help at test time?) and T10's oracle training runs (upper bound for training with
replanning). Neither is a baseline.

**T7 → T8.** Fix the margin `m` per map from T7 (the per-step median can differ between
`room_v1` and `obstacles_25p`). Make `replan_margin` a per-run flag; don't hard-code it.

---

## Later (not Phase 1 unless T7 or T9 says so)

- **Temporal-distance term** (doc 4.3) — only if T7's correlation is low.
- **Goal term** L_goal (doc 4.1) — optional; needs a "goal-state" observation (agent placed
  on the goal cell) embedded with `Actor.embed`, and a small λ.
- **Random-cut control for T10** (proposed 2027-01-02). T10's oracle-trained policy beats
  T0; Option A's doesn't, but Option A also cuts ~3× less often. Train with cuts after each
  action with probability ≈ 0.18 (the slip rate, no information; new `random_p` signal in
  `monitor.py`, default off), 2 maps × 2 seeds, T10f `open_loop`. Matches the oracle → the
  gain is from cutting, not detecting. Matches T0 → a better slip signal is the lever.
- **Longer plans via a 2-turn pretraining corpus** (`transitions_left=2`). Plans are ~3–4
  actions at every horizon we have (levels 20–30: 3.96, `EVIDENCE.md` §12.0), because the
  corpus holds only straight lines and single turns. Test-time replanning can only pay once
  plans are long enough to have something left to cut.
- **Option B, small world model** (doc 4.2) — encoder E + predictor P trained
  self-predictively on replay data, P rolled through the plan for the target. A separate task
  set once Option A has Phase 1 numbers to beat.
