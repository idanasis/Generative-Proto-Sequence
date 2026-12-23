# Generative Proto-Sequence (GPS)

RL agent that proposes multi-action "proto-plans": an actor emits a latent `z`, a decoder
turns `z` into an action sequence, a critic scores it.

**Current work: a small version of closed-loop GPS** — replanning. Today the agent commits to
a generated sequence and executes it in full; the new code lets it re-evaluate mid-sequence.
This is the thesis, and it is also the paper's own named future work (§6: "a re-planning
component, and mechanisms that will adapt the maximal length of the generated sequences based
on both available information and local environment complexity").

The preceding work — replacing the paper's single-shot MLP decoder with a small causal
Transformer (minGPT-style) and comparing the two — is **finished**. Its results are the
baseline the replanning work builds on.

## Before proposing or running experiments

**Read [`EVIDENCE.md`](EVIDENCE.md) §11 first** (current state), then
[`RESULTS.md`](RESULTS.md). They hold current results, the methodology that earned itself
through failed runs, and a table of metrics and flags that silently lie or do nothing.
Detailed history is in
[`generative/models/dense_autoencoder/TRANSFORMER_INTEGRATION.md`](generative/models/dense_autoencoder/TRANSFORMER_INTEGRATION.md)
§7–§9.

Two agents have now proposed well-argued experiment plans that were wrong because they
trusted a number without checking how it was produced. Check `EVIDENCE.md` §11 before
trusting anything you read in a log or in wandb.

## What the baseline hands the replanning work

- **Build on the pretrained + frozen decoder** (`--initialize_decoder_from_pretrained
  --no-train_decoder_end_to_end`), not the end-to-end default. Under end-to-end training the
  actor and decoder co-adapt until plan length is pinned to **exactly 3.000 on every map and
  every state**. Four architecture levers failed to unpin it. A pretrained decoder emits
  **3.35–3.47** and varies — 4 runs out of 4. **Adaptive plan length is not reachable from
  the end-to-end configuration**: the quantity you want to make state-dependent is already
  constant before you start. See `EVIDENCE.md` §11.3 and §11.9.
- **Decoder size: 1 layer / 2 heads / 8 embd = 1,192 params.** The historical 2/4/32 (26,688)
  is 10.8× the MLP it replaces and overfits badly. `EVIDENCE.md` §11.1.
- **Pretrain a matching checkpoint first** — `pretrain_decoder.py`, 8 minutes on CPU, no GPU
  slot. Shape flags must match the RL run or `load_state_dict` rejects the file.

## Non-negotiables

- **`actor_learning_rate` is regime-specific. 1e-3 is not a global default.** On the
  paper-protocol cell (`room_v1` @100, levels 20–30, 1.5M, frozen MLP) the 1e-4 default
  scores **0.198** and 1e-3 scores **0.836**, reproducing the paper's ASR, SGF *and* PER at
  once. In this repo's own regime — end-to-end, obstacles, levels 1–14, 1M — it goes the
  other way: the MLP falls 0.636 → 0.327 and 0.399 → 0.277 while the GPT is unchanged.
  **Use 1e-4 at levels 1–14, 1e-3 for the paper cell, and state which you measured.**
  `EVIDENCE.md` §11.10. **Nothing in this project ever established that the inherited default
  config was a good config** — question it for any new knob, and verify the fix in the regime
  you intend to use it in, not the one where you found it.
- **Noise floor is map- and regime-dependent.** ~0.094 at 100 training pairs, ~0.015 at 500.
  A difference smaller than that is not a result. **Two seeds per config at 100 pairs.**
  `--no-torch_deterministic` makes a re-run an independent sample — `j1` passes it,
  `j2` needs its 3rd argument set to `1` or the re-run is byte-identical.
- **One variable per run**, built on the current best config, not on a superseded baseline.
- **Pin the GPU type** in every sbatch: `--gpus=gtx_1080:1`. A bare `--gpus=1` silently
  hands out `rtx_2080`/`rtx_3090` and breaks comparability.
- **Never commit a wandb API key.** One was auto-revoked for being committed here.
  Credentials belong in `~/.netrc`.
- Keep new behaviour behind a default-off flag so it is A/B-able.
- **Budget: 1M steps minimum** on any non-trivial map. Every completed 1M run on a cluttered
  map landed in 0.93–0.99; no 500k run did. A 500k number is a floor, not a result. If "best
  val step" is within ~10% of the budget, the run was cut short.

## Tooling

| script | answers |
|---|---|
| `inventory.py` | every run in `sbatch/logs/` as one row: config in, success out. Run it **before** proposing an experiment — the cell may already exist. Reports which log families it cannot parse. |
| `compare_runs.py` | side-by-side metrics for named logs |
| `pretrain_decoder.py` | offline VAE pretraining; reports reconstruction, plan diversity, plan-length distribution |

## Experiments live in `sbatch/`

`e*` runtime (settled), `a*`/`b*`/`d*`/`f*`/`g*`/`h*` accuracy (superseded), **`j1`/`j2` the
current comparison pair**, `p1` pretraining. Each file documents its own hypothesis, the
evidence motivating it, and how to read its result — follow that style. Every run writes
`WALL_CLOCK_HOURS` and its config to wandb.

`j1` (Transformer) and `j2` (paper's MLP, run from the pinned worktree at `6f627a2`) take
long positional argument chains; both end with `actor_lr`. Read the header comments before
using them — the defaults reproduce historical runs bit-for-bit, which is deliberate.

## Cluster

**Check the GPU cap before planning a batch — it moves.** 3 as of 2026-12-23; it was ≥4 on
2026-12-20 (jobs 25678106–109 all ran concurrently) and this file said 5 before that. Nobody
is notified when it changes and Slurm keeps no user-visible history, so treat any number
written here as stale. The cap is `gres/gpu` on the **`gpu-part` partition QOS** —
*not* on the job's own QOS (`normal`, which sets no limit), which is why `scontrol show job`
looks innocent. Scripts say `--partition=main` and Slurm reroutes them to `gpu` ("GPU
Parameter Set ! Using GPU Partition"), which is how that QOS applies. Extras queue as `PD`
with reason `QOSMaxGRESPerUser`. Authoritative check:

```bash
sacctmgr -n show qos format=name%20,maxtresperuser%40
```

A **queued** job runs against whatever is checked out when it *starts*, not when it was
submitted — check `squeue --me` before switching branches or committing on the cluster.
Running jobs are unaffected. The 3-GPU cap makes this sharper than it used to be: a 4-arm
comparison lands in two waves, so the late arm can read newer code than its siblings unless
the checkout is frozen until every arm is `R`.
