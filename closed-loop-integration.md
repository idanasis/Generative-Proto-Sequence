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
  - *Result:* pending (run on the cluster).
