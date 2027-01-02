# Evidence log — Transformer decoder for GPS

**Read this before proposing experiments.** It is the current state and the rules that
earned themselves through failed runs. Full technical detail is in
[`generative/models/dense_autoencoder/TRANSFORMER_INTEGRATION.md`](generative/models/dense_autoencoder/TRANSFORMER_INTEGRATION.md)
§7–§10; this file is the orientation layer.

**Writing a summary or a report from this file? Start at §9** — it names the metric the work
is about (replanning frequency), where to find it, and how it has to be qualified. Leading
with success rate will produce a misleading document.

**§10 is a refuted fix** for the one failing environment. Read it before proposing anything
that normalises or rescales the actor's latent `z`.

> ### ⚠ §11 SUPERSEDES MUCH OF THIS FILE (2026-11-18)
>
> **The decoder was 10.8× oversized. That one error accounts for every weak result in this
> file, including the `24x24_empty` failure that §8 and §10 are built around.**
>
> | cell | 26,688 | **1,192** | MLP (2,466) |
> |---|---|---|---|
> | `24x24_empty` @500 | 0.110 | **1.000** | 0.987 |
> | `obstacles_15p` @100 | 0.497 | **0.968** | 0.636 |
> | `obstacles_25p` @100 | 0.487 | **0.825** | 0.399 |
> | `16x16_empty` @100 | 0.530 | **0.891** | 0.883 |
>
> Three findings land after everything in §1–§10 was written, and two of them reverse
> explicit advice given below:
>
> 1. **Decoder size was the dominant lever, downward.** §6's "do not re-open capacity" only
>    ever considered *larger* decoders (F1/F2 at 152,512 params). **Nobody tried smaller.**
>    Every accuracy conclusion in §1, §4, §8 and §9 was measured on a decoder 10.8× the
>    size of the one it was being compared against.
> 2. **Reconstruction pretraining is done.** §6 calls it "blocked on ~a day's work". It took
>    8 minutes and it works — 194/256 unique plans and **11 distinct plan lengths**.
> 3. **`24x24_empty` is solved — §8's diagnosis and §10's whole premise are void.** Nine
>    runs failed there; all nine held the decoder at ≥3× the MLP's size. The `z`-magnitude
>    story (§8, §10, Table 6) is impossible: the decoder is **pre-LN with a learned
>    `z_proj`**, so a uniform rescale of `z` is absorbed by training. The narrow actor `z`
>    was a symptom of an overfit decoder.
>
> Also: the plan-length hypothesis is refuted at 1M on both open maps, and the MLP's
> single-seed numbers in §8 are not safe — its spread at 100 pairs is **0.094**.
>
> **The two headline claims, stated carefully (§11.7):**
> - **At 500 pairs success is a tie** — GPT 0.978 vs MLP 0.984 over seven maps — **with
>   1.7–3.5× fewer replanning events and better path optimality on all seven.**
> - **At 100 pairs the GPT wins outright**, 0.785 vs 0.644 over five maps.
>
> Both decoders now reach ~1.0 on `24x24_empty`, so that cell is a **tie, not a win**. An
> earlier version of §11.2 said it beat the MLP's 0.973; the MLP's second seed is 1.000.
>
> Read **§11** before trusting any number in §1, §4, §8, §9 or §10.

Branch: `transformer-integration` (PR #2 against `liadgiladi:main`, draft).
Task: from-scratch end-to-end RL (`--train_decoder_end_to_end
--no-initialize_decoder_from_pretrained`) across all 7 maps the repo ships — §8.
Thesis direction after the baseline closes: **adaptive replanning with the Transformer**,
which §8's fixed-3-action finding is the motivation for.

---

## 1. Where things stand

### 1.1 The headline — the gap was the dataset, not the architecture

Everything in §1.4 below was measured at **100 training pairs**, the paper's protocol. At
that size both decoders are data-starved and the comparison measures starvation. Raising
the training set closes the gap completely:

| training pairs | coverage | GPT (tuned) | MLP | gap |
|---|---|---|---|---|
| 100 | 5.6% | 0.725 ± 0.018 (n=5) | 0.794 | −0.069 |
| 300 | 16.9% | 0.897 (g1) | *h2 in flight* | ? |
| **500** | **28.1%** | **0.990** (g2) | **0.982** (h1) | **+0.008 — tied** |

So **the deficit was never architectural.** Every symptom diagnosed in §4 — the actor
collapse, the length-1 plans, the 200k stall, the 0.17 train/val gap — is a symptom of
overfitting a tiny fraction of the space, and all of them dissolve at 500. Do not spend
another run on capacity, heads, or optimiser tuning aimed at that 0.069.

> **This table is corridors only — see §8 for the other six maps.** At matched 1M budgets the
> Transformer lands within 0.04 of the MLP on five of them and fails completely on
> `24x24_empty`. Corridors is the only map where it is ahead.
>
> Coverage (28.1% here vs 3–7% elsewhere) explains why 100 pairs looked starved on this map.
> It does **not** explain the cross-map results — the MLP reaches 0.973 on 24x24_empty at
> 0.8% coverage. An earlier version of this file claimed coverage was the ordering variable;
> it is not.

### 1.2 The real result — sequence-level efficiency at tied success

g2 vs h1, both 500 pairs, both at the success ceiling. This is what GPS actually claims,
and it is invisible in accuracy alone:

| metric | GPT | MLP | |
|---|---|---|---|
| success | 0.990 | 0.982 | tied |
| **decoder generations/ep** | **3.36** | 13.34 | **4.0× fewer decisions** |
| **agent step ratio** | **0.936** | 0.573 | **near-optimal paths** |
| actions/ep | 10.1 | 25.1 | 2.5× shorter episodes |
| valid actions/seq | 3.01 | 2.06 | longer usable plans |
| revisits (global) | 0.12 | 1.94 | **16× less wandering** |
| wall-clock / optimal step | **0.0041s** | 0.0102s | 2.5× cheaper per unit progress |
| inference / decision | 0.0029s | 0.0025s | per-call cost ≈ equal |

Note the last two rows together: a single decode is *slightly more expensive* for the
Transformer, and it still wins 2.5× on wall-clock per optimal step, because it needs 4×
fewer of them. **That is the sequence-level argument, measured.**

> **Largely confirmed by §8, with corridors the extreme case.** 64 free cells in 1-wide
> passages means almost no branch points, so the 4× decision advantage and the 0.936/0.573
> step-ratio gap are both bigger here than anywhere else. Across the other six maps at
> matched budgets the **decision-count advantage holds everywhere** (2–3×) and the
> **step-ratio advantage holds on five of seven** — it trails only on `obstacles_15p` and
> `24x24_empty`. Quote §8's table rather than this one: the margins here are corridors-sized.

### 1.3 Multi-environment sweep — complete (2026-11-09)

> **Superseded — §11.** Every GPT number in this sweep used a **26,688**-parameter decoder
> against an MLP with 2,466. At 1,192 params `24x24_empty` goes **0.110 → 1.000** and the
> "one complete failure" does not exist. Four of the seven maps have been re-run; §8's table
> is still the only complete 500-pair sweep, but read it as what an oversized decoder does.

All seven maps, both decoders, 500 pairs, matched 1M budgets. **Near-parity on six maps
(within 0.04), one complete failure on `24x24_empty`** (0.110 vs 0.973, two seeds). The
Transformer wins only on corridors. Full table and the three sub-findings in **§8**:

- the 500k budget, not the architecture, produced the apparent rout — obstacles_25p went
  0.505 → 0.915 at 1M
- the length penalty is **load-bearing**, not the cause of the fixed-plan behaviour: at
  `weight 0` the agent collapses to 0.20–0.24 on every cluttered map
- `24x24_empty` is diagnosed: the decoder is healthy there, but the actor's `z` is 2.7×
  smaller **in magnitude, not in variety** (`std/norm` is identical to a working map), so the
  prefix is drowned out in an unnormalised residual stream
- at **100 pairs** the Transformer is flat at ~0.50 across four maps (range 0.033, below the
  noise floor) while the MLP ranges 0.40–0.93 — it is insensitive to map difficulty, because
  a ~20-plan repertoire cannot span what an open map needs

> **Writing this up? Read §9 first.** `decoder generations per episode` is the headline
> metric for the replanning thesis, not success rate — §9 says what it means, where to find
> it, and how it must be qualified.

### 1.4 The 100-pair study (superseded, kept for the mechanism it established)

| config | test success | seeds | note |
|---|---|---|---|
| **MLP decoder (the target)** | **0.794** | 1 | 10.4h, 1M steps |
| prior GPT run, pre-fixes | 0.509 | 1 | 50.3h |
| GPT baseline, post-fixes | 0.418 | 0.432, 0.403 | 1M steps |
| soft feedback alone (B2) | 0.480 | 0.479, 0.481 | worse than A3 |
| length 5e-4 (A3) | 0.619 | 0.582, 0.611, 0.665 | |
| A3 + soft feedback (D2) | 0.683 | 0.691, 0.675 | real gain, +0.064 |
| A3 + actor lr 3e-4 (D3) | 0.445 | 1 | **refuted** — see §3 |
| **length 2e-3 (D4/D6)** ← **best** | **0.725** | 0.741, 0.709 | 500k, ~4.3h |
| length 2e-3 + soft feedback (D7) | 0.734 | 1 | +0.009 — noise |
| length 4e-3 (D8) | 0.742 | 1 | +0.017 — noise |

Runs are 500k steps unless noted; validation peaks ~265k–355k so 500k loses nothing.

**Best-known config** (`sbatch/d6_d4_repeat.sbatch`): 1 candidate,
`--sequence_length_weight 0.002`, bands 4–10, `--min_qf_value -20.0`, 500k steps,
`--no-torch_deterministic`, `--decoder_use_cuda_graph`.

**The length penalty is the dominant lever and it has plateaued** (5e-4 → 0.619,
2e-3 → 0.725, 4e-3 → 0.742; the last step is inside the noise). **Soft feedback overlaps
with it rather than composing**: worth +0.064 on top of A3, only +0.009 on top of D4 —
both are routes to exploiting longer plans, so once the penalty forces them long, the
gradient fix adds nothing. Assuming additivity would have predicted 0.805.

**P1 — the 1M-step run at the baseline's own step count** (`sbatch/p1_full_1m.sbatch`,
deterministic, matching the MLP's settings): **0.706 test, 11.98h, best validation at step
200,000.** Same as the 500k runs, so 500k was never a handicap and every comparison above
stands.

**Headline: 0.726 ± 0.018** — the strong-length-penalty family, five runs:

| run | config | test |
|---|---|---|
| D4 | length 2e-3 | 0.741 |
| D6 | length 2e-3 | 0.709 |
| P1 | length 2e-3, 1M steps, deterministic | 0.706 |
| D7 | length 2e-3 + soft feedback | 0.734 |
| D8 | length 4e-3 | 0.742 |

Pooling is justified because **no variant is distinguishable from another** (D7 +0.009 and
D8 +0.017 against the 2e-3 runs, both inside the noise), so these are five samples of one
effect rather than five different results. Restricting to the three repeated 2e-3 seeds
gives 0.719 ± 0.019 — the same picture, less data.

Note **0.74 was reached twice independently** (D4 at 0.741, D8 at 0.742), so the top of the
range is not a single lucky draw. Still, quote the **mean, not the maximum**: picking 0.742
because it is the largest cell is selecting on noise, especially against a baseline that is
itself a single seed.

**Gap to the MLP: 0.068** (0.794 − 0.726), ≈3.8σ at sd 0.018 — it does not look like noise.
An earlier note in this file called it "~1.5σ, not clearly distinguishable"; that used A3's
looser spread (0.042). The one caveat is that the MLP is a **single seed** with no variance
estimate of its own, so 0.794 could itself be a high draw.

> **Superseded by §1.1.** The gap is real at 100 pairs and gone at 500. It measured which
> decoder degrades more gracefully under data starvation, not which decoder is better.

**Runtime: parity, not a win.** 50.3h → 11.98h deterministic at 1M steps, against the MLP's
10:24:26 — and ours skipped the periodic test evaluations the baseline paid for (~1.3h), so
at matched logging it is ~28% slower. The 4× improvement over where this started is real;
"faster than the MLP" is not.

**The stall (§4) was also a 100-pair artifact** — it is overfitting a tiny training set, not
a capacity ceiling. §4 is kept because its *mechanism* findings (decoder healthy, actor
collapsed, what the length penalty actually changes) still hold and still inform
`check_z_influence.py` readings.

---

## 2. Rules that cost us runs to learn

1. **Noise floor is 0.019–0.042 (1σ), config-dependent.** Three A3 seeds gave
   0.582 / 0.611 / 0.665 (sd 0.042); three of the best config gave 0.741 / 0.709 / 0.706
   (sd 0.019). At n=1000 test episodes SE ≈ 0.016, so run-to-run variance dominates. **Use
   the looser figure when judging a new config** (a 2σ result needs ~+0.084) and the tighter
   one only when you have seeds of that exact config.
2. **Two seeds per config.** Almost every number in the integration doc is single-seed.
   `--no-torch_deterministic` makes a re-run an independent sample without changing `--seed`.
3. **One variable per run**, and **build on the current best**, not on a baseline already
   beaten. Wave D changes exactly one flag each against A3.
4. **Judge mechanism, not just score.** A change can be right and still land inside the
   noise. Track `actor/embedding_cosine` and plan length alongside success — a config that
   moves the mechanism but not the score has still taught you something.
5. **500k steps is enough on corridors only — it does not transfer.** Validation peaks at
   200k–355k there, and P1's full 1M scored the same. **On every other map 500k truncates.**
   Three sweep cells peaked at 470k–499,999 and recovered +0.107 to +0.410 when re-run at
   1M; reading them at 500k produced a conclusion that was wrong for two days. **Always
   check `best val mean global step` against the budget** — within ~10% of it means the run
   was cut short and its score is a floor, not a measurement. `j1` takes the budget as a
   4th argument.
6. **Check the data regime before blaming the model.** `--train_dataset_size 100` is a
   starvation regime, and starvation looks exactly like a capacity ceiling: fast early
   learning, a hard plateau, a wide train/val gap. We spent wave D, F and most of §4 inside
   it. **Run one 500-pair control before any architectural hypothesis** — it is the same
   cost as the experiment and it decides whether the experiment is worth running at all.
7. **Never judge a run on success rate alone.** On the easy maps it saturates at ~1.0 and
   separates nothing; on the hard ones it hides *why*. The informative axes are decisions
   per episode, path optimality and plan length — and they can point opposite ways from
   success (§8: the Transformer halves the decisions and still loses). Run
   `compare_runs.py`, not `grep mean success`, and see **§9** for which columns to report.
8. **Pin the GPU type.** `--gpus=gtx_1080:1`, never a bare `--gpus=1` — the partition has
   `gtx_1080`, `rtx_2080` and `rtx_3090`, and one experiment silently landed on different
   silicon. (GPU model barely affects *speed* here — the workload is CPU-side dispatch
   bound, 7% between a 1080 Ti and a 2080 Ti — but it affects comparability.)

---

## 3. Traps — things that lie or silently do nothing

Each of these cost real time. Check them before trusting a measurement.

| trap | what happens |
|---|---|
| **`mean cosine similarity all pairs`** (logged) | Reduces the **head** axis of a `(batch, n_heads, embed)` tensor, not the embedding axis. At 1 head it degenerates to sign agreement; at 5 heads it measures something else. **Only comparable between runs with the same head count.** Use **`actor/embedding_cosine`** (added later) or `check_z_influence.py`. |
| **`actor/embedding_cosine`** — even the correct one | A **mechanism signal, not a performance proxy.** D2 and D3 both roughly halved it (0.337 / 0.375 vs a 0.641 control) and scored 0.691 and **0.445** — opposite directions. Forcing actor diversity can cost you 0.17. Never judge a config on this alone. |
| **Cosine barely moves when the actor *does* differ** | A 0.961 checkpoint and a 0.099 checkpoint of the same config differ by **0.011** in actor cosine (0.7639 vs 0.7746) — indistinguishable — while `std across embedding dims` differs **2.8×** (0.0271 vs 0.0097), which is the quantity that tracks the failure (§8). Every actor diagnosis in §4 and wave D was read off cosine. **Prefer `std / norm`**, which `check_z_influence.py` now prints: cosine is scale-free but insensitive, raw `std` is sensitive but confounded by `z` magnitude, and the ratio is both. |
| **`max_qf_value`** | Dead config unless `min_qf_value` is also set — the clip is gated on it being non-`None`. It was never active in *any* run in this repo, including the 0.794 MLP baseline. |
| **`--sequence_length_weight` / `--invalid_actions_weight`** | Were no-ops: `compute_sequence_lengths_differentiable` ended in `torch.floor`, which has zero gradient, so the penalties were logged and could not influence training. **Fixed** — and removing that one line is what produced A3's +0.15. |
| **wandb TEST columns showing `-`** | The final test metrics log under `test-eval-with-critic/*`; the columns usually displayed are the **periodic** `test-eval-with-critic-<step>/*`, which our configs disable via `--eval_test_dataset_during_training_freq -1`. Also, before the fix, final metrics were written with no step and dropped entirely. Runs before that fix have empty columns — their numbers are in the slurm logs. |
| **`mean length action sequences`** (logged) | Averages over **unique** sequences, not over all states. The log said 3.17 while the per-state mean was 1.01. Both true, very different meanings. |
| **`--diversity_weight`** | Compares *pairs of actor heads*. At `n_proto_plan_candidates=1` there are no pairs and the term is identically zero. Needs >1 head to do anything. |
| **`--sequence_length_weight` + head count** | Asserts `len(min_lengths_per_head) == n_proto_plan_candidates`. The 5-element defaults crash at 1 candidate — pass single-element bands. |
| **`n_proto_plan_candidates > 1`** | The Bellman target takes `argmax` over candidates — maximisation bias, a no-op at 1 candidate. At 5 it diverged: peak at step 60k, then 250k steps of decay, then NaN. Needs `--min_qf_value` before retrying. |
| **`--actor_grad_clip`** | Applies to **both** the actor and the decoder. Their gradient norms differ by an order of magnitude — actor 0.2–0.4, decoder 2–16 — so a value that merely guards the actor throttles the decoder 2–16× every step. F2 died at step 61.5k where the unclipped F1 reached 159k. Clip the actor only, or add a separate decoder value. |
| **`handle_nan_weights`** | Dead code that rebinds `param.data`. If ever wired up it silently invalidates every captured CUDA graph. |
| **`torch_deterministic`** | Costs 1.71× runtime — via cuBLAS (`CUBLAS_WORKSPACE_CONFIG`), not the convolutions (`conv2d` is 1.2% of the loop). |
| **The MLP baseline tree is unpatched** | `~/gps-mlp-baseline` sits at 6f627a2, the paper's code drop, and **predates every §7–§9 fix**: accumulating decoder gradient, inference-time dropout, `torch.floor`. Deliberate — it is the published method as published — but **state the asymmetry when reporting**. The dropout one does not apply (the MLP has no dropout layers); the gradient one does. |
| **`--train_dataset_size` default (100)** | Not a neutral setting. See rule 6 — it is a starvation regime that mimics a capacity ceiling. Both `j1`/`j2` now default to 500; the paper's protocol is the third/second positional argument. |
| **`--train_dataset_size` is not comparable across maps** | It is an absolute count drawn from pools that differ by orders of magnitude, because the maps differ in free space. 500 pairs is **28.1%** of `corridors_v1`'s train pool (64 free cells!), 5.8% of `room_v1`'s, 3.1% of `16x16_empty`'s, 0.7% of `24x24_empty`'s. **Comparing maps at a fixed count conflates difficulty with coverage** — the Transformer's 0.990 on corridors and 0.838 on rooms is mostly this. Quote coverage, or set the size per map (§8 has the table). |
| **`max_level` (default 14) caps the horizon on every map** | The dataset only ever contains start/goal pairs with optimal path ≤ 14 — so **no map tests long horizons**, whatever its size. 8x8's diameter is 14 (levels 1–14 = 100% of the map), 16x16's is 30 (76% of pairs usable), 24x24's is 46 (46%). **24x24 is short paths on a large canvas, not a longer horizon.** Any horizon-scaling claim needs `max_level` raised with the map, which also changes the pool and the data regime. |
| **`grep -m1` on an MLP log gives an early-training number** | `j2` does not pass `--eval_test_dataset_during_training_freq -1`, so MLP logs contain **many** `test dataset with critic mean success:` lines — the periodic evaluations — and the final one is last, not first. A `grep -m1` over the j2 sweep logs returned 0.12–0.33 where the true finals were 0.95–1.00, which inverted the entire sweep conclusion. **Use `compare_runs.py`** (it takes the last match) or `grep ... \| tail -1`. |
| **1.0 success on 8x8** | Not leakage — the splits are disjoint (`simplegrid_dataset.py` partitions each level into `[:train]`, `[train:train+eval]`, `[train+eval:]`). It is saturation: a trivial empty grid with a quarter of its pairs in the training set. **8x8 success carries no information**; read the sequence-level metrics or drop the row. |
| **wandb SDK** | 0.16.4 cannot authenticate against the current backend (`CommError: 'NoneType' object has no attribute 'get'`), and its interactive `wandb login` rejects modern 86-char `wandb_v1_` keys with a 40-char check. Upgrade the SDK; write `~/.netrc` directly if the prompt refuses the key. Never commit the key — one was auto-revoked for exactly that. |

---

## 4. Diagnosis: what is actually wrong

Measured by `check_z_influence.py` on a trained checkpoint (256 samples):

```
PART A -- decoder, fed random z
  untrained decoder (control)    unique(trimmed)=20/256   mean_len=3.06
  trained decoder                unique(trimmed)=44/256   mean_len=1.77

PART B -- actor, fed real observations
  mean pairwise cosine similarity = 0.7783   (1.0 = all identical)
  sequences from actor z          unique(trimmed)=5/256   mean_len=1.01
```

**The decoder is healthy** — *more* responsive to `z` after training than at init.
**The actor collapsed**: near-constant embeddings, and it asks for 1-action plans almost
everywhere. The proto-plan method had degenerated into a 1-step policy.

Two candidate causes, still not fully separated:

- **(a) Safe local optimum.** A length-1 plan cannot commit to a wrong multi-step move, so
  the critic prefers it. *Supported by A3*: forcing plans longer gave +0.15.
- **(b) Weak gradient to the actor.** Actor gradient norm 0.197–0.265 vs the MLP's 0.387;
  across a full run the MLP's actor embedding cosine moved 1.0 → 0.507 while ours moved
  0.706 → 0.619 (old metric units). *Weakly supported*: B2, the purpose-built test, landed
  inside the noise at 0.479.

**Current reading: (a) is the stronger effect, (b) is unresolved.** Wave D's D2 tests
whether (b) only pays off once (a) is fixed — soft feedback has little chain to act on when
plans are length 1.

### The stall — the open problem

From `best val mean global step`:

| | best validation at step | still improving at 1M? |
|---|---|---|
| **MLP (0.794)** | **999,999** | **yes — 0.794 is a lower bound** |
| **Transformer (0.706 at 1M)** | **200,000** | no — plateaus, then declines |

And at **matched steps** the MLP is also ahead: **0.77 val at ~215k vs 0.72 at 200k.**

So this is **not** a sample-efficiency trade. The MLP dominates at every point *and* keeps
climbing; the Transformer simply stops after 200k. Any claim that the Transformer learns
faster is wrong — an earlier version of this file said so before the matched-step numbers
came in.

"Learns fast, then stalls" is the signature of a **capacity ceiling**, not a bad optimiser.
And there is a specific suspect: §6.3 shrank the decoder from `n_layer=3, n_embd=64`
(152,512 params) to `n_layer=2, n_embd=32` (26,688) **to save runtime** — and §7.2 later
measured the decoder as ~100% dispatch overhead, where `embd 32→16` is 3.5× fewer params
and 1.6% faster. **The shrink bought almost nothing and was decided before that was known.**

#### Capacity: two runs, two different failures — **unresolved, not refuted**

| run | config | outcome |
|---|---|---|
| **F1** | `n_layer 3, n_embd 64` | NaN at step **159,000** in the *actor* (`cnn.0.weight`); test 0.657 |
| **F2** | F1 + `--actor_grad_clip 1.0` | NaN at step **61,500**, same layer; test 0.391 |

Neither number is a capacity result — both are best-checkpoint scores from runs that died
before their peak (the 2e-3 family peaks around 200k).

**F1 was on the same trajectory when it died**, which is the important part:

| | best val | at step |
|---|---|---|
| P1 (`n_layer 2, n_embd 32`) | 0.64 | 140,000 |
| F1 (`n_layer 3, n_embd 64`) | **0.65** | 150,000 |

P1 went on to peak at 0.72 around 200k; F1 never got there. So "bigger is worse" is **not**
what was observed — the larger decoder was marginally ahead and then destabilised.

**F2's clip was misconfigured, and that is the lesson.** A single value was applied to both
networks, but their gradient scales differ by an order of magnitude: the actor runs 0.2–0.4
(so 1.0 barely bites) while the decoder runs 2–16. Clipping both at 1.0 cut the decoder
2–16× on every step — an effective learning-rate collapse, not a safety net. The actor then
absorbed more of the adaptation and failed *sooner*. Any retry must clip the actor only, or
use separate values.

**Verdict: dropped, not because capacity was refuted but because the expected value is low.**
F1 was ahead by 0.01 at matched steps, so even a clean win looks like +0.02–0.05, inside the
noise band. Two runs spent; a third is poor value at ~0.74.

Read the **stall step**, not only the score:

- best-val step **moves past 200k** → capacity was binding; sweep further (`n_layer 4`,
  `n_embd 128`) before anything else
- still **~200k at ~0.72** → capacity is not it; look at the length-penalty schedule
  (it contributes ~71% of the Q term at 2e-3 and keeps pushing after plans are long enough),
  critic saturation, or overfitting to the 100 training pairs
- **worse** → the larger decoder is harder to optimise from sparse reward, which is what
  §6.3 originally argued, and the question closes

Two free checks on `p1`'s log that narrow it further, not yet done:

```bash
L=$(ls sbatch/logs/p1_full_1m-*.out)
grep "losses/critic_values" "$L" | awk 'NR%20==0' | tail -10          # pinned near 1.0 = critic stops discriminating
grep "val dataset with critic mean success" "$L" | awk 'NR%20==0' | tail -10   # plateau vs decline
```

### What A3 changed, measured

Same diagnostic on A3's checkpoint (`kind-bush-24`, 0.582) vs the baseline above:

| | baseline (0.432) | A3 (0.582) |
|---|---|---|
| mean_len from actor `z` | 1.01 | **2.53** |
| unique plans from actor `z` | 5/256 | **17/256** |
| actor embedding cosine | 0.7783 | 0.7892 (unchanged) |
| decoder on *random* `z` | 44 / 1.77 | 47 / 1.99 (barely moved) |

**A3 did not fix the actor.** It made the decoder spread the actor's still-narrow
`z`-region across longer, more varied plans. Note Part A barely moved while Part B moved a
lot — training only reshapes the region the actor visits. So the actor collapse in §4 above
is still intact, and every actor-targeted lever remains untested.

`mean_len` also settled at 2.53 against a band asking for ≥ 4, so the penalty is
under-powered — D4 tests a 4× weight.

---

## 5. Tooling

| script | answers |
|---|---|
| `check_z_influence.py` | Actor collapse vs decoder collapse, offline from checkpoints. The diagnostic that produced §4 above. |
| `eval_checkpoint.py` / `sbatch/eval_checkpoint.sbatch` | Test-set evaluation against saved checkpoints — recovers numbers from runs that died before their own final eval. Minutes, not hours. |
| `bench_decoder.py` / `sbatch/e0_bench_decoder.sbatch` | Per-call decoder cost: MLP vs GPT vs CUDA-graph vs CPU. |
| `sbatch/e0`–`e8` | The runtime matrix (eval cost, determinism cost, CUDA-graph win). Settled; see §7.2. |
| `sbatch/a1`–`a3`, `b2`, `d1`–`d8` | Accuracy experiments. `a1`/`a2` are stale 5-candidate versions without `--min_qf_value`. `d6` is the best-known config. |
| `sbatch/p1_full_1m.sbatch` | The headline run: best config at the baseline's 1M steps, deterministic, matched settings. |
| `sbatch/f1_capacity_restore.sbatch`, `f2_capacity_clipped.sbatch` | Decoder capacity. Both NaN'd in the actor before reaching their peak — see §4. Dropped. |
| `compare_runs.py` | **The reporting tool.** Parses both trees' logs for the full GPS metric set — decoder generations, agent step ratio, valid/unused actions, revisits, timing — and prints them side by side. `--csv` to write. Flags runs that died before their final eval rather than presenting partial numbers as comparable. |
| `sbatch/g1`–`g2_train_data_*.sbatch` | 300 / 500 training pairs. **The experiment that resolved the whole investigation** — see §1.1. |
| `sbatch/g3_d8_repeat.sbatch` | Second seed of length 4e-3 — decides whether the reportable figure is 0.726 or ~0.74. |
| `sbatch/g4_multihead_clipped.sbatch` | Multi-head retry with Q clipping and actor clipping, the guards A1–A3 lacked. **Diverged anyway** — aborted on a non-finite gradient at step 143,000 of 500k. See §6: multi-head is refuted. |
| `sbatch/h1`/`h2_mlp_*pairs.sbatch` | The MLP at 500 / 300 pairs — the matched-data baseline for g2 / g1. |
| `sbatch/i1`–`i3_empty_*.sbatch` | `16x16_empty` at 100 pairs. Superseded by the `j`-series at 500; run them only for a paper-protocol comparison. |
| **`sbatch/j1_gpt_map.sbatch`**, **`j2_mlp_map.sbatch`** | **Parameterised by map** — the multi-environment sweep (§8). `j1 <map> [length_weight] [pairs] [total_steps]`, `j2 <map> [pairs]`; both default to 500 pairs, j1 to 500k steps. `j1 <map> 0` is the no-length-penalty arm; `j1 <map> 0.002 500 1000000` matches the MLP's budget. |
| `sbatch/j3_dqn_map.sbatch` | Plain DQN, the non-GPS arm. **Not needed for the decoder comparison** — j1 and j2 are both GPS — and the paper already publishes DQN/TempoRL/DAR baselines. Kept in case a GPS-vs-RL claim is ever wanted in-house. |

Checkpoints live in `runs/<wandb-run-name>/{actor,critic,decoder}`, written whenever
validation success improves. **Only the validation evaluation ever saves**; the train and
test evaluations are logging only.

---

## 6. Parked, with reasons — do not re-propose without reading these

- **Multi-head (`n_proto_plan_candidates > 1`)** — **REFUTED, 4 runs for 4 divergences.**
  A1/A2/A3 peaked ~60k and NaN'd; `g4`, the retry *with* `--min_qf_value` and actor clipping,
  peaked at 95k and aborted on a non-finite gradient at step **143,000** of 500k. The Q clip
  does not fix it. And the partial run is not merely unstable, it is worse on every axis —
  against `d6` on the same map and data: success **0.543 vs 0.709**, decoder generations/ep
  **17.59 vs 4.50**, plan length **1.53 vs 3.02**, step ratio **0.539 vs 0.81**, global
  revisits **3.688 vs 0.386**. It destroys exactly the sequence-level behaviour that makes
  the Transformer worth having. Do not retry without a different stabiliser (double-Q for the
  maximisation bias in the Bellman `argmax`, §3), and note the score is a best-checkpoint
  value from a 29%-complete run.
  *It was proposed as a fix for the plan-repertoire limit — more heads, more distinct plans.
  It delivers the opposite: shorter plans and 4× more decisions.*
- **`z` at every position** (instead of prefix-only conditioning) — **the leading untried
  lever; its parking rationale was wrong.** It was parked because "§4 Part A shows the
  decoder already responds well to `z`" — but **Part A feeds `z` from a wide random prior,
  and the operating regime is `std/norm ≈ 0.12`, i.e. nearly constant `z`.** Part A never
  tested the regime the decoder actually runs in. The measurement that matters: the decoder
  produces **60–64/256** distinct plans from random `z` but only **15–26/256** from the
  actor's. §8.6's explanation (a) predicts exactly this — the MLP maps `z` → all 50 logits in
  one linear layer so a near-identical `z` still perturbs every position, while the
  Transformer's autoregressive chain washes small differences out against accumulating token
  history, since `z` enters once as a prefix. Unlike `--decoder_normalize_z` (§10) this adds
  influence without discarding magnitude, which room's regression showed is state information.
- **`--include_actor_embedding_in_critic_input`** (direct `dQ/dz`) — needs two fixes first:
  four call sites unpack 5 values from `DenseVAE.forward`, which returns 4; and those calls
  encode sub-sequences with the VAE **encoder**, which gets no gradient in from-scratch E2E
  runs, so the stored `z` would be noise. Also a design risk: with `z` in the critic's
  input, the actor can raise Q by moving `z` without the decoded sequence improving.
- **Reconstruction pretraining** — ~~the only substantial lever left~~ **DONE, see §11.3.**
  It was never blocked on a day's work: `pretrain_decoder.py` + `sbatch/p1_pretrain_decoder.sbatch`
  run it in **8 minutes on CPU**. Result: train exact 1.000 / val exact 0.750, **194/256**
  unique plans from random `z` (against the end-to-end decoder's 64/256) and **11 distinct
  plan lengths** (against a hard constant of 3.000). The stale `__main__` block in
  `dense_var_auto_encoder_vin_1.py` had rotted against the Transformer refactor, which is
  probably why this looked expensive.
- **More knob-turning on length / soft feedback** — finished, and D7/D8 are the proof.
  Stacking soft feedback on the best config gained +0.009; doubling the length weight
  gained +0.017. Both inside the 0.042 noise floor. Do not re-sweep these.
- **Runtime work** — done. `torch.compile` fails on sm_61 (Triton needs ≥7.0); CPU decoding
  is worse; shrinking the model gains ~1.6% because the cost is dispatch, not arithmetic.
  *(That last measurement is why `f1_capacity_restore` is worth running: the §6.3 shrink
  traded capacity for a speedup that does not exist.)*

### Next, in order

> **This list is superseded — see §11.** "The baseline comparison is closed" was wrong in
> both directions: the 100-pair deficit was a decoder-size artifact (§11.1), and the
> 500-pair "near-parity" cells rest on an MLP column that was `n=1` because `j2` never
> varied its seed (§11.5). The current order is:
>
> 1. **Land the 1,192-param follow-ups** (24241292–95): second seed at 100 pairs, the
>    500-pair regression check, and transfer to `room_v1` / `obstacles_25p`.
>    **Done — all five 100-pair cells are n=2 (§11.1), and `24x24_empty` is solved (§11.2).**
> 2. **Rebuild §8's 500-pair sweep at 1,192 params.** Four of seven maps re-run
>    (`24x24_empty`, `16x16_empty`, `room_v1`, `obstacles_25p`); `8x8`, `corridors` and
>    `obstacles_15p` not yet. §8's table remains the only complete 500-pair sweep, and its
>    GPT column is measured on a 10.8×-oversized decoder.
> 3. ~~**Run the paper protocol**, both arms pretrained and frozen (§11.3).~~
>    **Done — §11.8.3 (levels 20–30) and §11.9 (levels 1–14).** The effect reverses sign
>    between the two horizons, for both decoders alike. Everything in §8 and §11.7 is
>    therefore **GPS-E2E, not GPS**.
> 4. **Then the thesis** — state-dependent plan length. §11.3 shows a pretrained decoder
>    already emits 11 distinct lengths, and §11.9 shows some of that spread **survives RL
>    training** (3.465 vs the universal 3.000). The mechanism is available *and* reachable;
>    the frozen-pretrained configuration is where to build it.

**The baseline comparison is closed** (§8): near-parity on six maps at matched budgets, one
failure, and the length penalty confirmed load-bearing rather than harmful.

1. **Re-generate the sequence-level metrics from the 1M logs.** §8 and §9's `gen/ep`, step
   ratio and plan-length figures are all from the 500k runs. One `compare_runs.py` call.
2. **`24x24_empty` — diagnosed; the obvious fix is REFUTED, see §10.** Normalising `z`'s
   magnitude neither helped 24x24 nor left a working map intact, because `z` magnitude turns
   out to carry state information. The decoder is healthy there; the
   actor's `z` is 2.8× narrower than on a working map, and the actor reaches only 23% of the
   decoder's plan range against room's 43% (§8). Two things left, both cheap:
   - **re-run `check_z_influence.py` on both checkpoints** and read the new `std / norm`
     line. Low `std` *with* a low norm → scale `z_proj` (§6.4) or LayerNorm `z`, a
     decoder-side one-liner. Low `std` at a normal norm → genuine collapse, actor-side.
   - **add a Part-B-only mode** so the same probe runs against an MLP-tree checkpoint. That
     answers whether the actor narrows because the map is large or because the Transformer
     passes it a weaker gradient (§4(b)) — i.e. whether this is a map problem or a decoder
     problem.
3. **Then the thesis: make plan length state-dependent.** A policy that commits to 3 actions
   whether it is in a corridor or a cluttered room is doing fixed-stride, not sequence-level,
   decision making. Candidates: a learned stop token, per-state length conditioning, or
   letting the critic choose among candidate plans of differing length (needs
   `n_proto_plan_candidates > 1`, see §3). **It must match the length penalty, which is
   load-bearing** — at `weight 0` the agent collapses to 0.20–0.24 (§8).
4. **Reconstruction pretraining** — unchanged in priority; addresses sequence *quality*, not
   the length rigidity.

**Do not** re-open ~~capacity~~, multi-head-for-accuracy, or soft-feedback tuning: all were
aimed at the corridors-only 0.069 gap, which §1.1 shows was data starvation.

> **The capacity exclusion was wrong, and expensively so — see §11.1.** F1/F2 tested
> `n_layer 3, n_embd 64` (152,512 params) and both NaN'd, so this line generalised "bigger
> does not help" into "capacity is closed". **Nobody ever tried smaller.** The decoder being
> replaced has **2,466** parameters; ours had **26,688**, 10.8× larger. Shrinking it to
> 1,192 is worth **+0.363** on `16x16_empty` @100. Multi-head and soft-feedback remain
> closed.

---

## 7. Running and reading

```bash
sbatch sbatch/j1_gpt_map.sbatch 16x16_empty           # Transformer on any map, 500 pairs
sbatch sbatch/j2_mlp_map.sbatch 16x16_empty           # the MLP baseline for it
sbatch sbatch/d6_d4_repeat.sbatch                     # best-known config, corridors, ~4.5h
sbatch sbatch/eval_checkpoint.sbatch runs/<run-dir>   # recover a dead run's test numbers
```

**Reading results — use `compare_runs.py`, not grep.** Success rate alone saturates on the
easy maps and hides the mechanism on the hard ones; §9 lists the columns to report. A
`grep -m1` on an MLP log returns an *early-training* number (§3) — this has inverted a
conclusion once already.

```bash
poetry run python compare_runs.py --csv all_maps.csv sbatch/logs/j1_*.out sbatch/logs/j2_*.out
grep "=== J1:" sbatch/logs/j1_*.out        # which map each log ran -- not in the filename
```

```bash
# single-run spot checks
grep -E "^test dataset with critic.* mean success" <log>
grep "best val mean global step" <log> | tail -1   # ~500k means it was cut short
grep "actor embedding cosine" <log> | head -2      # mechanism signal: early vs late
grep "actor embedding cosine" <log> | tail -2
```

In wandb, add the column **`test-eval-with-critic/mean_episodic_success`** once; it is
populated automatically for runs after the §9.6 fix.

A NaN no longer destroys a run's result: the gradient-monitoring abort and `select_action`
both degrade gracefully so the final test evaluation still runs against the best saved
checkpoint.

---

## 8. Multi-environment sweep — 500 pairs, GPT vs MLP

The paper evaluates 9 environments; **this repo ships 7** (both 24x24 obstacle maps are
absent).

```bash
MAPS="8x8_empty 16x16_empty 16x16_room_v1 16x16_obstacles_v1_15p 16x16_obstacles_v1_25p 24x24_empty"
for m in $MAPS; do
  sbatch sbatch/j1_gpt_map.sbatch "$m"
  sbatch sbatch/j2_mlp_map.sbatch "$m"
done
```

**Complete, 2026-11-09, at matched 1M budgets. Near-parity on six maps, one hard failure.**

| map | cov. | GPT succ | MLP succ | gap | GPT gen/ep | MLP gen/ep | GPT ratio | MLP ratio | GPT budget |
|---|---|---|---|---|---|---|---|---|---|
| 8x8_empty | 24.8% | 1.000 | 1.000 | 0.000 | **2.19** | 3.92 | **0.977** | 0.934 | 500k |
| 16x16_empty | 3.1% | 0.994 | 1.000 | −0.006 | **3.42** | 5.73 | **0.946** | 0.889 | 1M |
| 16x16_corridors_v1 | 28.1% | 0.990 | 0.982 | **+0.008** | **3.36** | 13.34 | **0.936** | 0.573 | 500k |
| 16x16_obstacles_v1_15p | 4.4% | 0.949 | 0.987 | −0.038 | **4.98** | 10.66 | 0.755 | **0.825** | 1M |
| 16x16_room_v1 | 5.8% | 0.945 *(.961/.929)* | 0.980 | −0.035 | **4.56** | 11.56 | **0.805** | 0.774 | 1M, n=2 |
| 16x16_obstacles_v1_25p | 6.7% | 0.915 *(.924/.905)* | 0.953 | −0.038 | **4.83** | 13.66 | **0.785** | 0.701 | 1M, n=2 |
| **24x24_empty** | 0.8% | **0.110** *(.120/.099)* | **0.973** | **−0.863** | 7.16 | 12.40 | 0.640 | **0.717** | 500k, n=2 |

**Six of seven maps are within 0.04 on success; one fails completely.** Against a 0.019–0.042
noise floor and a single-seed MLP, the −0.035/−0.038 cells are barely distinguishable from a
tie.

**And at matched budget the Transformer wins on both efficiency axes:** 2–3× fewer decisions
per episode on *every* map, and a better agent step ratio on **five of seven** (8x8, empty,
corridors, room, obstacles_25p). Only `obstacles_15p` and `24x24` favour the MLP on path
quality. An earlier version of this section, written from the 500k runs, said the step-ratio
advantage "inverts on every cluttered map" — that was truncation, not a property of the
decoder.

#### The 500k budget was most of the apparent gap

`--total_timesteps 500000` was validated on corridors, where validation peaks ~200k. It does
not transfer. The first sweep ran GPT at 500k against MLP at 1M, and three cells hit the
budget wall (best validation at 470,000–499,999, still climbing):

| map | GPT @500k | **GPT @1M** | recovered |
|---|---|---|---|
| 16x16_room_v1 | 0.838 | **0.945** | +0.107 |
| 16x16_obstacles_v1_15p | 0.824 | **0.949** | +0.125 |
| 16x16_obstacles_v1_25p | 0.505 | **0.915** | **+0.410** |

An earlier version of this section read those 500k numbers as "the Transformer loses on every
non-trivial map." That was a truncation artifact. **Always check `best val mean global step`
against the budget before interpreting a score** (rule 5).

#### 24x24_empty — ~~the one genuine failure~~ **SOLVED, see §11.2**

> At a 1,192-parameter decoder this map scores **1.000** (MLP 0.973). Everything below
> diagnosed an overfit decoder's symptoms. The measurements are sound; the conclusions are
> not.

0.120 and 0.099 across two seeds against the MLP's 0.973, and **not truncation**: the first
seed peaked at 295k and then declined, so a longer budget will not help. Ruled out —

- **not coverage** — the MLP reaches 0.973 at the same 0.8%
- **not horizon** — `max_level 14` caps every map at 14-step paths
- **not the length penalty** — the `weight 0` arm scores 0.141, equally bad

> **Budget and data are now ruled out properly, and the numbers above are 500k — see §11.2.**
> Every GPT run on this map had been 500k while the MLP got 1M. At **1M**: 700 pairs →
> 0.115, 1,879 pairs → 0.128. The 1,879-pair run is **coverage-matched** to the
> `16x16_empty` cell that scores 0.994 (3.10% vs 3.05%), so data is eliminated, not merely
> argued away. The penalty-off arm also re-ran at 1M: **best val 0.19**, confirming "not the
> length penalty" at a budget that means something.
>
> The claim "a longer budget will not help" was correct here but was argued from
> plateau-then-decline at 500k, which is **not** valid reasoning — a completed 500k run on
> `room_v1` plateaued the same way at 0.27 while three 1M runs reached 0.97–0.99. Right
> answer, wrong method.

Something specific to the Transformer breaks on the 484-free-cell map while the MLP is
unaffected — it is the only cell where the two decoders are genuinely far apart.

**Diagnosed** by `check_z_influence.py` against a working checkpoint of the same config
(`unique-snow-60`, room_v1, 0.961) vs the failing one (`sunny-galaxy-68`, 0.099), both at
500 pairs:

| | room_v1 (0.961) | 24x24 (0.099) |
|---|---|---|
| Part A trained, unique trimmed (random `z`) | 60/256 | **64/256** |
| actor cosine | 0.7639 | 0.7746 |
| **actor `z`: std across dims** | **0.0271** | **0.0097** |
| plans from actor `z`, unique trimmed | 26/256 | 15/256 |

**The decoder is healthy on the failing map — marginally healthier than on the working one.**
64 distinct trimmed plans from random `z` vs room's 60. The decoder is not the cause.

**The actor's `z` is 2.8× narrower**, and the consequence is how much of the decoder's range
the actor actually reaches: room **26/60 = 43%**, 24x24 **15/64 = 23%**. Fifteen distinct
plans cannot cover 484 free cells; on corridors' 64 cells they can. That is the failure.

**Two readings, not yet separated** — `std` is not scale-invariant:

- **smaller-magnitude `z`** → decoder-side and cheap. `z_proj`'s init std (§6.4,
  `1/√16 ≈ 0.25`) is explicitly a tunable knob; a LayerNorm on `z` before projection would
  also make a small `z` still move the residual stream.
- **genuinely less diversity** → actor-side, and a poor road: §9.9 showed forcing actor
  diversity can cost 0.17.

`check_z_influence.py` now prints `mean L2 norm` and `std / norm` to tell them apart — a low
`std` with a proportionally low norm is magnitude, a low `std` at a normal norm is collapse.
**Re-run both checkpoints to read those two lines; it decides which fix applies.**

**Still open: is the narrowing caused by the map or by the Transformer?** The MLP's actor on
24x24 may be perfectly wide — its decoder maps `z` → all 50 logits in one linear layer and
passes a stronger gradient back (§4(b): actor grad norm 0.387 vs 0.197–0.265). Testing it
needs Part B against an MLP-tree checkpoint, which will not load here because the decoder
`state_dict` keys differ; it needs a Part-B-only mode. That decides whether the problem is
"large maps" or "the Transformer starves its own actor."

#### The length penalty is load-bearing

`j1 <map> 0` against the tuned config, both at 500k so the comparison is matched:

| map | plain (weight 0) | tuned (0.002) | penalty worth |
|---|---|---|---|
| 16x16_empty | 0.907 | 0.990 | +0.083 |
| 16x16_room_v1 | 0.226 | 0.838 | **+0.612** |
| 16x16_obstacles_v1_15p | 0.200 | 0.824 | **+0.624** |
| 16x16_obstacles_v1_25p | 0.244 | 0.505 | +0.261 |
| 24x24_empty | 0.141 | 0.120 | −0.021 (both failing) |

**Without it the agent collapses to 0.20–0.24 on every cluttered map.** So the penalty is not
the cause of the fixed-3-action behaviour to be removed — it is what makes the method work at
all. Any replacement (a learned stop token, state-dependent length) has to match it from the
start, not merely avoid its rigidity.

#### Plan length is rigid either way — the penalty moves a constant

`valid actions/seq` with and without the penalty:

| | empty | room | obs15 | obs25 | 24x24 |
|---|---|---|---|---|---|
| tuned (0.002) | 3.002 | 3.001 | 3.000 | 3.000 | 2.986 |
| **plain (0)** | **1.026** | **1.001** | **1.007** | **1.001** | **1.006** |
| MLP | 1.798 | 1.127 | 1.086 | 1.115 | 1.255 |

**The decoder has exactly two modes: 1.000 or 3.000, neither state-dependent.** The penalty
does not make plan length adaptive, it relocates the constant. That is the precise statement
of the problem an adaptive-replanning mechanism exists to solve.

**But note the MLP column.** It also runs short plans — 1.09 to 1.80 — and scores 0.95–1.00,
while the GPT at 1.00 scores 0.20–0.24. **Short plans are therefore not the problem in
themselves; the GPT's individual action choices are worse**, and the 3-action penalty
compensates for that rather than exploiting commitment. Do not design on the premise that
commitment is what makes GPS work — on this evidence it is a workaround for weaker per-step
action quality.

**Coverage is not the explanatory variable** for any of this — the MLP scores 0.973 on
24x24_empty at **0.8%**. Coverage explains only why corridors at 100 pairs looked starved
(§1.1).

#### The 100-pair axis — the Transformer is blind to map difficulty

The same four maps at the paper's 100-pair protocol, both arms at 1M steps:

| map | coverage | GPT | MLP | gap |
|---|---|---|---|---|
| 16x16_empty | 0.6% | 0.520 | **0.930** | −0.410 |
| 16x16_obstacles_v1_15p | 0.9% | 0.497 | **0.636** | −0.139 |
| 16x16_room_v1 | 1.2% | 0.515 | 0.507 | +0.008 |
| 16x16_obstacles_v1_25p | 1.3% | **0.487** | 0.399 | **+0.088** |

> **Both columns of the first row are superseded — see §11.1.** The GPT's 0.520 was a
> **26,688-parameter** decoder; at 1,192 parameters the same cell scores **0.893**. The
> MLP's 0.930 is one seed; a second gave **0.836**, so the target is **0.883 ± 0.047**.
> Matched on decoder size, the GPT is at or above the MLP here. The −0.410 that the rest of
> this section is built on was a capacity artifact, not a property of the architecture.

**2–2, and the GPT wins on the hardest map while losing badly on the easiest.** But the
scores are not the finding — the *variances* are:

| | range across the four maps |
|---|---|
| **GPT** | 0.487–0.520 = **0.033** (below the 0.042 noise floor) |
| MLP | 0.399–0.930 = **0.531** |

**The Transformer scores statistically the same on an empty grid and on 25% clutter.** It is
insensitive to map difficulty. The MLP tracks difficulty exactly as expected (0.930 empty →
0.636 light clutter → 0.507 rooms → 0.399 heavy clutter), which is what a decoder actually
solving the navigation problem looks like.

**Why the empty maps are the GPT's worst case — and it is not coverage.** Empty maps have
the most free cells, so a fixed pair count buys the *least* coverage there; yet the MLP does
**better** with less data when the map is open (0.930 at 0.6%) than with more data when it is
cluttered (0.636 at 0.9%). On an open grid the optimal plan is a smooth function of the
goal's relative offset, so 100 examples teach a rule that generalises. Clutter shatters that
rule into special cases.

The Transformer cannot exploit that regularity, because an open map needs a near-continuum of
plans and the actor supplies only **15–26 distinct ones across 256 states** (§8 diagnosis
above). Walls do the constraining for it; open space does not. **Its bottleneck — plan
diversity — bites hardest exactly where diversity matters most.** This is also why corridors
is its best map: 1-wide passages require the fewest distinct plans of any environment here.

`24x24_empty` is the compounded extreme: the largest open space (most diversity required)
*and* the smallest `z` magnitude (2.7× below a working map, so the least diversity
delivered). Hence 0.110 rather than the ~0.50 the other starved maps give.

**Falsifiable prediction:** if `--decoder_normalize_z` recovers 24x24 substantially,
`z`-resolution was the dominant term; if it recovers only partly, the plan-repertoire limit
is a separate and real constraint — and that is the one an adaptive-replanning mechanism
addresses.

**Caveat for reporting:** deterministic inference costs far more here than the historical
~0.10 — 0.399/0.067 and 0.507/0.113 on two of these runs, a 0.33–0.39 drop. The policy is
leaning on sampling noise, which is a signature of under-training rather than breakage, and
the paper's protocol number is the deterministic one when `deterministic_inference` is true.

#### The mechanism: the Transformer emits a rigid 3-action plan everywhere

| `valid actions/seq` | 8x8 | empty | room | obs15 | obs25 | 24x24 |
|---|---|---|---|---|---|---|
| **GPT** | 3.003 | 3.002 | **3.000** | **3.000** | **3.000** | **3.000** |
| MLP | 1.638 | 1.798 | 1.127 | 1.086 | 1.115 | 1.255 |

Exactly 3.000 across four structurally different maps is a degenerate policy, not adaptation
— and the length bands ask for 4–10. On corridors a blind multi-step commitment is nearly
free (1-wide passages, no branch points); on cluttered maps it is actively wrong. The cost
shows up in the derived metrics: the GPT's step ratio is **worse than the MLP's on every
hard map** (0.735/0.705/0.636/0.601 vs 0.774/0.825/0.701/0.717) and its global revisits are
higher (1.16/0.96/1.39/2.12 vs 0.75/0.46/1.29/1.20).

The §1.2 decision-count advantage does survive — about half the generations per episode on
every map — but here it buys worse paths and lower success, where on corridors it bought
both. **A fixed 3-action commitment is the whole story, and corridors is the one map where
it is free.**

Open: whether the rigidity is the length penalty's doing. The `j1 <map> 0` arms on
`16x16_empty`, `room_v1` and `obstacles_15p` (jobs 23971719–21) test exactly that.

### Coverage, and what matched coverage would cost

`--train_dataset_size 500` on every map is **not** a controlled comparison. Train-pool sizes
at levels 1–14, by BFS over each map's free cells:

| map | free cells | train pool | 500 = | @6% | @15% | @28% |
|---|---|---|---|---|---|---|
| 16x16_corridors_v1 | **64** | 1,778 | **28.1%** | 107 | 267 | 498 |
| 16x16_obstacles_v1_25p | 147 | 7,452 | 6.7% | 447 | 1,118 | 2,087 |
| 16x16_room_v1 | 160 | 8,626 | 5.8% | 518 | 1,294 | 2,415 |
| 16x16_obstacles_v1_15p | 167 | 11,454 | 4.4% | 687 | 1,718 | 3,207 |
| 16x16_empty | 196 | 16,380 | 3.1% | 983 | 2,457 | 4,586 |

Matching coverage at 28% means ~2,000–4,600 pairs on the open maps against corridors' 500.
A matched-coverage sweep is a *different, more expensive* experiment; this one is a
fixed-budget sweep and should be reported as such.

### The questions it answered

- **Does path optimality survive clutter?** **No.** The 0.936 step ratio was corridors-only;
  under clutter the MLP overtakes on every map (§8 table). This was the sweep's main job.
- **~~Does the advantage scale with horizon?~~** Not answerable here — `max_level 14` fixes
  the horizon on every map (caveat below). Map size varies the observation and the coverage,
  not the horizon.

### Caveat — the sweep cannot answer the horizon question

`max_level` defaults to 14, so **every map is capped at 14-step optimal paths**. Map size
changes the observation and how much of the space 500 pairs covers; it does **not** change
the horizon. An earlier version of this section claimed 24x24 was the long-horizon case and
told readers to watch for the `n_actions_in_seq=10` ceiling there — wrong. That ceiling
(two generations minimum for a 14-step path) binds equally on every map.

Coverage at levels 1–14, which is what actually varies:

By BFS over each map's actual free cells (the three "empty" maps are not all equally empty —
16x16 and 24x24 carry a wall border, 8x8 does not):

| map | free cells | reachable pairs | at level 1–14 | train pool | 500 pairs = |
|---|---|---|---|---|---|
| 8x8_empty | 64 | 4,032 | 4,032 (**100%**) | 2,016 | **24.8%** |
| 16x16_empty | 196 | 38,220 | 32,760 (86%) | 16,380 | 3.1% |
| 24x24_empty | 484 | 233,772 | 121,240 (52%) | 60,620 | 0.8% |

So **8x8 is saturated by construction** — its diameter *is* 14, so levels 1–14 is the whole
map and 500 pairs is a quarter of every pair that exists. Expect 1.0 from both decoders and
read only the sequence-level columns there.

(Coverage does **not** order the results — the MLP reaches 0.973 on 24x24_empty at 0.8%.
It explains only why 100 pairs looked starved on corridors, §1.1.)

A genuine horizon-scaling experiment needs `max_level` raised with the map (e.g. 14 / 30 /
46), which changes the pool size too and so needs the data regime re-fixed per map. That is
a different sweep, not a re-read of this one.

### Known asymmetries, to state when reporting

1. **500 pairs, not the paper's 100.** Deliberate (§1.1) — at 100 the comparison measures
   starvation. Any direct comparison to the paper's published numbers must use 100.
2. **The MLP tree is unpatched** — accumulating decoder gradient, see §3.
3. **1M steps for the MLP, 500k for the GPT** in the first sweep. Not an oversight: the
   MLP's best validation landed at step 999,999 on corridors (still climbing) while the
   Transformer peaks around 200k, so equal budgets would have handicapped the MLP. But it
   did not transfer — three GPT cells hit their budget wall (⚠ above) and are being re-run
   at 1M. Quote the 1M numbers once they land.
4. **n=1 per cell** in the first sweep. A 4× ratio is safe to quote; anything under ~1.5×
   is not, and the −0.010 on 16x16_empty is not a result. Second seeds are in flight on the
   four maps the conclusion rests on.
5. **The Transformer has a working length penalty; the MLP's is dead.** `torch.floor`
   (§3) silently disabled `--sequence_length_weight` in the paper's tree, so `j2` runs
   without it while `j1` runs at 0.002. The `j1 <map> 0` arms are the control.

---

## 9. Reporting — the metric this work is actually about

**For anyone writing this up: lead with replanning frequency, not success rate.**

Success rate answers "did it reach the goal", which both decoders do on the easy maps and
which the MLP simply wins on the hard ones. It is the *control* variable. The thesis
direction is **adaptive replanning with a Transformer**, and the quantity that measures
replanning is:

### `decoder generations per episode`

| where | exact name |
|---|---|
| slurm log | `test dataset with critic mean num decoder generations: <value>` |
| `compare_runs.py` | row `decoder generations/ep` |
| wandb | `test-eval-with-critic/mean_num_decoder_generations` (and the `-deterministic` variant) |
| source | `gps_simplegrid_levels.py:595` — incremented once per `get_reward_per_sequence` call |

**What it is.** The number of times the decoder was invoked to produce a fresh plan during
one episode — i.e. **how many times the agent replanned**. It is counted over successful
episodes only and averaged across the 1,000 test episodes.

**Why it is the right headline.** GPS's whole claim is that acting over sequences means
deciding less often. This is that claim as a number. A policy that replans at every step is
doing single-step control with extra machinery; one that replans 3 times per episode is
genuinely operating at the sequence level. Current baseline, 500 pairs:

| | corridors | 8x8 | empty | room | obs15 | obs25 | 24x24 |
|---|---|---|---|---|---|---|---|
| **GPT** (best budget) | **3.36** | **2.19** | **3.42** | **4.56** | **4.98** | **4.83** | **7.16** |
| MLP | 13.34 | 3.92 | 5.73 | 11.56 | 10.66 | 13.66 | 12.40 |

The Transformer replans **2–3× less often on every map**, and 4× less on corridors. This is
the one result that holds across the entire sweep without qualification.

**How it must be qualified — never quote it alone.** The metric is trivially gamed: emit one
enormous plan, replan once, fail the episode. Three companions make it honest, and all three
come out of the same `compare_runs.py` table:

| companion | why |
|---|---|
| `success` | did it actually reach the goal? Fewer decisions at lower success is not a win. |
| `agent step ratio` | optimal steps ÷ actual steps. Fewer decisions that produce *longer wandering paths* is not a win either. At matched 1M budgets the Transformer is **ahead on five of seven maps** here; it trails on `obstacles_15p` (0.755 vs 0.825) and `24x24_empty` (0.640 vs 0.717). |
| `valid actions/seq` | the emitted plan length. Pinned at **3.000** with the length penalty and **1.000** without it, on every map — a constant either way, never state-dependent. **This is the defect the thesis addresses.** |

**The honest summary of the baseline**, as of 2026-11-09 (matched 1M budgets):

> At matched training budgets the Transformer decoder reaches the goal about as often as the
> MLP on six of seven environments — within 0.04, and ahead on `16x16_corridors_v1` — while
> replanning **2–3× less often on every map** and following more direct paths on five of the
> seven. It fails completely on the largest map, `24x24_empty` (0.11 vs 0.97 across two
> seeds), for reasons not yet explained.

The motivation for adaptive replanning is not in that summary but in the mechanism behind it:
**plan length is a constant, not a decision.** The decoder emits 3.000 actions with the
length penalty and 1.000 without it, on every map (§8) — it never adapts to the state. The
commitment is cheap and works; *choosing when to commit* does not exist yet.

Two caveats a write-up must carry: the length penalty producing the 3-action plan is
**load-bearing** (at `weight 0` success collapses to 0.20–0.24), and the MLP achieves 0.95–1.00
with plans of 1.09–1.80, so **short plans are not the deficiency** — the Transformer's
per-step action quality is.

### Also worth a table in any write-up

| metric | log name | what it adds |
|---|---|---|
| `agent step ratio` | `mean agent step ratio in sequences per episode` | path optimality, 0–1 |
| `valid actions/seq` | `mean num valid actions in sequences per episode` | plan length (despite the name — it is `len(actions)`, `gps_simplegrid_levels.py:609`) |
| `unused actions/seq` | `mean num unused actions in sequences per episode` | plan waste: emitted minus executed |
| `revisits (global)` | `mean global visited position count in sequences per episode` | wandering |
| `wall-clock / optimal step` | `average wall-clock time per optimal step` | compute per unit of real progress |
| `inference / decision` | `average inference time per decision` | per-call cost; near-identical between decoders, which is what makes the decision *count* the interesting axis |

Generate all of them with:

```bash
python compare_runs.py --csv all_maps.csv sbatch/logs/j1_*.out sbatch/logs/j2_*.out
```

---

## 10. REFUTED — normalising `z` magnitude (`--decoder_normalize_z`)

**Do not re-propose this.** It was derived from a measurement, implemented, tested on four
maps, and it does not work.

> **Its whole premise is void — see §11.2.** This section exists to fix `24x24_empty`, which
> turned out to be an oversized decoder (1,192 params → **1.000**). And the mechanism argued
> below — that a small `z` is "drowned out" in an unnormalised residual stream — is
> impossible: the decoder is **pre-LN** with a **learned `z_proj`**, so a uniform rescale of
> `z` is absorbed by training. That, not "`z` magnitude is state information", is why the
> flag did nothing on 24x24. Keep this section for the lesson about choosing regression maps
> with headroom.

The code lives on branch **`normalize-test`** and is deliberately **not** on this branch:
every number in §1–§9 predates it and none of them depend on it.

### The hypothesis

§8 diagnosed `24x24_empty` (GPT 0.110 n=2 vs MLP 0.973): the decoder is healthy there
(64/256 unique plans from random `z`, better than a working map's 60) and the actor has
**not** collapsed — its `z` carries the same relative variety as on a working map
(`std/norm` 0.1246 vs 0.1306, within 5%) at **2.7× smaller magnitude** (norm 0.0782 vs
0.2079), reaching only 23% of the decoder's plan range against room's 43%.

`z` enters the Transformer as a prefix token competing with fixed-scale token embeddings in
a residual stream that is **not** normalised (§6.4), so a small `z` is drowned out. The MLP
decoder has no residual stream and absorbs a uniform rescale in its weights. That asymmetry
predicts the failure exactly.

### The change

`--decoder_normalize_z` (default off) + `--decoder_z_scale_init` (default 0.2). In
`GPT._project_z`, `z` is rescaled to a learnable fixed norm before `z_proj`:

```python
z = z / (z.norm(p=2, dim=-1, keepdim=True) + 1e-6) * self.z_scale
```

Verified offline before launching: flag off is **bit-identical** to the historical path;
flag on is magnitude-invariant (logits for `z` at room's norm vs 24x24's differ by 0.26 off,
**2e-6** on). A plain `nn.LayerNorm` was rejected because unit per-dim variance would scale
the prefix ~19× beyond what `z_proj`'s init was tuned for.

### The result — it does not work

Validation at the point both prior 24x24 seeds had already peaked:

| map | step | best val with the flag | without |
|---|---|---|---|
| **24x24_empty** | 241k | **0.18** | 0.21 / 0.24 at 230k–295k |
| **16x16_room_v1** | 402k | **0.39** | ~0.7–0.8 by this step (0.81 @500k, 0.99 @1M) |
| 16x16_corridors_v1 | 446k | 1.0 | 1.0 — unchanged |
| 16x16_empty | 460k | 1.0 | 1.0 — unchanged |

**No gain on the target map, and a large regression on room.** Corridors and 16x16_empty sit
at the 1.0 ceiling, so they cannot show harm either way — **`room_v1` was the only
informative regression cell, and it moved.** Choose regression maps that have headroom.

### Why — and what it rules out

Mean pairwise cosine between `z` vectors is **0.76**: they point in broadly similar
directions. When directions are that similar, much of how the actor distinguishes one state
from another must live in the **magnitude**. Normalising `‖z‖` to a constant deletes exactly
that, which is what room's −0.4 is measuring.

**So `z` magnitude is state information, not an artifact.** An earlier version of this
section argued the opposite ("its scale is incidental, like any conditioning signal"). Room
refutes it.

This rules out the whole family of fixes that *replace* `‖z‖` with a constant — L2
normalisation, LayerNorm, RMSNorm on `z`. A viable repair has to raise the **global** scale
while preserving **per-state relative** magnitude: a learnable gain (`z * g`), or
standardising the norm against a running batch average rather than against a fixed target.
Neither is tested.

(One alternative not separable from a single run: normalising also changes the gradient
geometry, so room's regression could be an optimisation effect rather than information loss.
Distinguishing them needs the learnable-gain variant above, which preserves the information
and changes only the scale.)

### Status of the §8 diagnosis

**Unaffected.** 24x24's `z` really is 2.7× smaller with the same relative spread, and the
actor still reaches only 23% of the decoder's plan range there. What this experiment removes
is one candidate *repair*, not the diagnosis.

The other live explanation is the **plan-repertoire limit** — 15–26 distinct plans across
256 states (§8) — which also explains why the GPT is flat at ~0.50 across four maps of very
different difficulty at 100 pairs. That is the constraint an adaptive-replanning mechanism
addresses, and it is now the leading one.

> **Preliminary:** the table above is validation at 241k–460k steps, read while the four runs
> were still going (jobs 24060410–13). The direction is unambiguous but the final test
> numbers are not in yet. Update this section when they land.

---

## 11. Current state (2026-11-18) — read this before §1, §4, §8, §9 or §10

Three findings, two of which reverse advice given above.

### 11.1 Decoder size was the dominant lever — **downward**

`16x16_empty` @100 pairs, 1M steps, decoder shape the only variable:

| n_layer / n_head / n_embd | params | vs MLP (2,466) | test success |
|---|---|---|---|
| **1 / 2 / 8** | **1,192** | **0.5×** | **0.893** |
| 1 / 4 / 16 | 3,920 | 1.6× | 0.647 |
| 2 / 4 / 16 | 7,200 | 2.9× | 0.670 |
| 1 / 4 / 32 | 13,984 | 5.7× | 0.552 |
| 2 / 4 / 32 (historical default) | 26,688 | 10.8× | 0.520 / 0.540 |

Monotone in size. The baseline is replicated (0.520, 0.540) so the trend is not a seed
artifact. **+0.363 from deleting parameters.**

And the MLP target was never 0.930 — that was one seed. A second gave **0.836**:

| 16x16_empty @100 | success |
|---|---|
| GPT, 1,192 params | **0.893** (n=1) |
| MLP, 2,466 params | **0.883** (0.930 / 0.836) |

**At matched decoder size the Transformer is at or above the MLP in the paper's data
regime.** Replicated: **0.893 / 0.889**, a spread of 0.004.

#### The full 100-pair picture at 1,192 params (2026-11-17)

All 1M steps, `--train_dataset_size 100`, the paper's protocol. MLP figures from `j2`.

| map | GPT succ | MLP succ | GPT gen/ep | MLP gen/ep | reduction | GPT ratio | MLP ratio | GPT plan len |
|---|---|---|---|---|---|---|---|---|
| 16x16_obstacles_v1_15p | **0.968** *(.957/.978)* | 0.636 | **5.40** | 19.16 | **3.5×** | **0.696** | 0.561 | 3.03 |
| 16x16_empty | **0.891** *(.893/.889)* | 0.883 *(.930/.836)* | **5.67** | 8.47 | **1.5×** | **0.780** | 0.762 | 3.05 |
| 16x16_obstacles_v1_25p | **0.825** *(.846/.803)* | 0.399 | **4.89** | 23.04 | **4.7×** | **0.773** | 0.366 | 3.00 |
| 16x16_corridors_v1 | 0.720 *(.744/.696)* | **0.794** | **5.01** | 13.34 | **2.7×** | 0.752 | — | 3.01 |
| 16x16_room_v1 | **0.520** *(.498/.541)* | 0.507 | **9.52** | 24.21 | **2.5×** | **0.516** | 0.452 | 3.06 |
| mean | **0.785** | 0.644 | | | | | | |

**Every cell is n=2.** Largest seed spread 0.048, so the +0.332 and +0.426 margins are far
outside it.

**The Transformer now wins the paper's data regime outright** — +0.149 mean success, fewer
decoder generations on every map (1.5–4.9×), and a better agent step ratio on every map.
Plan length stays at ~3.0 throughout, so none of this comes from degenerating into a
per-step policy. Contrast §8's 100-pair section, which recorded the GPT as flat at ~0.50
across all four maps and "insensitive to map difficulty" — that was the oversized decoder.

Two cells carry it: **`obstacles_15p` +0.332** and **`obstacles_25p` +0.426**, the two maps
the MLP handles worst. It ties `room_v1` (+0.013) and `16x16_empty` (+0.008), and **trails
only on `corridors`** (−0.074).

**`room_v1` is the one map the shrink barely helps** (0.515 → 0.520), and coverage does not
explain it — 1.2% against `obstacles_25p`'s 1.3%. It still wins the efficiency axes there
(9.52 vs 24.21 generations/ep). Unexplained; do not paper over it.

`unused actions/seq` is the one consistent cost: 0.46–0.73 against the MLP's 0.17, i.e.
~20% of emitted actions discarded against ~9%. State it; it is the price of committing to 3
actions.

#### At 500 pairs the shrink costs nothing

| map @500 | GPT 1,192 | GPT 26,688 | MLP | shrink Δ | GPT gen/ep | GPT ratio |
|---|---|---|---|---|---|---|
| **24x24_empty** | **1.000** | 0.110 | 0.973 | **+0.890** | **3.67** | **0.956** |
| 16x16_obstacles_v1_25p | **0.991** | 0.915 | 0.953 | **+0.076** | 3.74 | 0.882 |
| 16x16_empty | **1.000** | 0.994 | 1.000 | +0.006 | 3.07 | **0.993** |
| 16x16_room_v1 | 0.939 | 0.945 | 0.980 | −0.006 | 4.71 | 0.801 |

**No regression anywhere.** The smaller decoder is better at **both** data regimes, so this
is not a starved-regime-only fix — it is the default to adopt. A 0.993 step ratio on
`16x16_empty` is near-optimal pathing (26,688 gave 0.946, the MLP 0.889).

`room_v1` and `obstacles_25p` peaked at **980k and 955k**, still climbing at the 1M wall, so
both are lower bounds.

#### Convergence

GPT best-validation step is **215k–455k**; the MLP's is **965k and still climbing at the
budget wall**, so its 100-pair numbers are lower bounds. §4 read the Transformer's early
plateau as a capacity ceiling. With a right-sized decoder the same early stop lands at a
*better* score in ~4× fewer steps — it was overfitting, not saturating.

Why it was missed: §4 and §6 treated capacity as a *ceiling* and tested only upward (F1/F2,
152,512 params, both NaN'd). The hypothesis that 26,688 parameters **overfit 100 training
pairs** was never posed. Rule 6 ("check the data regime before blaming the model") had the
right instinct and was applied in only one direction.

**Not yet known, all in flight:** whether 1,192 holds at 500 pairs (24241293 — the 7,200
version gave 0.974 against 0.994, inside noise), and whether it transfers to cluttered maps
(24241294 room, 24241295 obstacles_25p). Do not adopt it as the default until those land.

### 11.2 `24x24_empty` — **SOLVED.** It was decoder capacity.

**1,192-parameter decoder, 500 pairs, 1M steps: success 1.000, n=2 (1.000 / 1.000)**,
against 0.110 at 26,688 params. Nothing else changed.

| 24x24_empty @500 | success | gen/ep | step ratio | plan len |
|---|---|---|---|---|
| **GPT 1,192** | **1.000** *(n=2)* | **3.59** | **0.963** | 3.00 |
| GPT 26,688 | 0.110 | 7.16 | 0.640 | 2.99 |
| MLP 2,466 | 0.987 *(.973/1.000)* | 8.32 | 0.823 | 1.55 |

**+0.890 from deleting parameters.** But note: **the MLP also reaches 1.000 here** once it
gets a proper non-deterministic second seed, so **success on this cell is a tie.** What is
not a tie is 3.59 vs 8.32 generations per episode and 0.963 vs 0.823 path optimality.

#### Nine failed runs, and why none of them found it

| varied | result | eliminated |
|---|---|---|
| 500 / 700 / 1,879 pairs | 0.110 / 0.115 / 0.128 | coverage (1,879 = 3.10%, matched to `16x16_empty`'s 3.05%) |
| 500k → 1M | no change | budget |
| `--sequence_length_weight 0` @1M | best val 0.19 | plan length |
| `--decoder_normalize_z` | 0.18 | `z` magnitude |
| 26,688 → 7,200 params | 0.147 | *read as "capacity eliminated" — wrong* |
| **7,200 → 1,192 params** | **1.000** | **the cause** |

Every one of those held the decoder at ≥3× the MLP's size. **The 7,200 run is the
instructive mistake**: +0.027 looked like noise and was taken as evidence against capacity,
when it was a partial move along a curve that only pays off below ~2,000 params.
`16x16_empty` has the same shape — 13,984 → 0.552, 7,200 → 0.670, 1,192 → 0.893. **A
two-point capacity sweep cannot rule capacity out.**

#### What §8 and §10 got wrong

§8's diagnosis was right that the actor reaches only 23% of the decoder's plan range on
24x24 against a working map's 43%. **Every causal story attached to it was wrong:**

- **`z` magnitude** (§8, §10, RESULTS Table 6) — impossible. The decoder is **pre-LN**
  (`ln_1`/`ln_2` before each branch, `ln_f` before the head) with a **learned `z_proj`**, so
  a uniform rescale of `z` is absorbed by training. That is why `--decoder_normalize_z`
  changed nothing on 24x24 while wrecking `room_v1`.
- **latent resolution** (16-D cannot separate 3.7× more situations) — refuted by the
  penalty-off run, which put plan length at ~1.0 and still scored 0.19.
- **plan repertoire as a cause** — the narrow actor `z` was a **symptom of an overfit
  decoder**, not an independent constraint. It disappears when the decoder is sized right.

The general form of the error: §4 framed the early plateau as a **capacity ceiling** and
looked upward. It was overfitting, and the fix was in the other direction.

### 11.3 Pretraining works, and it breaks the length constant

`pretrain_decoder.py`, 5,000 epochs, **8 minutes on CPU**, no GPU slot:

```
train exact 1.000   val exact 0.750   action-only acc 0.967
unique plans from random z: 194/256      (end-to-end RL decoder: 64/256)
plan length: 6.68 +/- 2.70, 11 distinct   (end-to-end: exactly 3.000, always)
```

**Eleven distinct plan lengths.** Four architecture levers (multi-head, `normalize_z`,
`z_all_positions`, length-weight tuning) failed to make plan length vary at all. A decoder
fitted to the length-1–10 corpus does it for free. **So the rigidity in §8 is caused by
end-to-end RL training, not by the Transformer.** That is direct support for the
adaptive-replanning thesis.

Posterior collapse is real but transient — diversity falls to 7/256 by epoch 20 and recovers
past 190/256 by epoch 1,000. Do not judge a pretraining run before ~1,500 epochs.

The checkpoint enables a **second, symmetric comparison** nobody has run: both arms with
`--initialize_decoder_from_pretrained --no-train_decoder_end_to_end`, the paper's actual
protocol. The MLP's checkpoint has shipped since `6f627a2`; only the GPT was missing one.

### 11.4 Refuted this week

- **Plan length is not why the MLP wins on open maps.** `16x16_empty` @100 with
  `--sequence_length_weight 0`: **0.246** against 0.520 with it. 24x24 @1M penalty-off: best
  val 0.19. The penalty is load-bearing on open maps too, and the MLP's ~1-action plans are
  not the source of its advantage. Predicted 0.7–0.9; got 0.246.
- **`--decoder_z_all_positions`** (branch `z-every-position`): corridors @500 0.984 vs 0.990
  (no regression), `room_v1` @100 **0.603 / 0.566** vs 0.515 (+0.070, n=2 — the only
  replicated positive), `16x16_empty` @100 0.544 vs 0.520 (inside noise). It does not move
  open maps, which is where the problem is.

### 11.5 Corrections to §2's rules

- **Rule 1's noise floor is map- and regime-dependent, and 100 pairs is far looser than
  0.042.** The MLP at `16x16_empty` @100 spans **0.930 / 0.836** — a 0.094 spread. At 500
  pairs the same decoder replicates to ±0.015 (`room_v1` 0.980/0.973, `obstacles_15p`
  0.987/0.972). **Two seeds per arm are mandatory at 100 pairs; one may do at 500.**
- **Rule 5 needs a corollary.** "Plateaued then declined at 500k" does **not** license
  skipping a 1M run: `room_v1` job 23971720 ran to completion at 500k, plateaued, and
  finished at **0.27**, while three 1M runs on the same config reached 0.97–0.99. Across the
  log set every completed 1M run on a cluttered map landed in 0.93–0.99 (5/5, spread ≤0.02)
  and **no** 500k run did. Treat any 500k number as a floor.
- **`j2` did not vary its seed.** It passes neither `--seed` nor `--no-torch_deterministic`
  against defaults `seed=123, torch_deterministic=True`, so re-running it reproduced the same
  run bit-for-bit — which is why the MLP column was n=1 everywhere while `j1` (which
  hardcodes `--no-torch_deterministic`) showed seed spread. **Fixed:** `j2 <map> [pairs] [1]`,
  third argument 1 for an independent sample.

### 11.7 The complete 500-pair sweep at 1,192 params (2026-11-24)

All seven maps, **GPT n=2 everywhere**, MLP n=2 on four. Both arms 1M steps. This replaces
§8's table and RESULTS.md Table 1.

| map | GPT | MLP | Δ | GPT gen/ep | MLP gen/ep | reduction | GPT ratio | MLP ratio |
|---|---|---|---|---|---|---|---|---|
| 8x8_empty | 1.000 | 1.000 | 0.000 | **2.15** | 3.92 | 1.8× | **0.985** | 0.934 |
| 24x24_empty | 1.000 | 0.987 | +0.013 | **3.59** | 8.32 | 2.3× | **0.963** | 0.823 |
| 16x16_empty | 0.997 | 1.000 | −0.003 | **3.43** | 5.73 | 1.7× | **0.949** | 0.889 |
| 16x16_corridors_v1 | 0.987 | 0.991 | −0.004 | **3.19** | 8.61 | 2.7× | **0.957** | 0.896 |
| 16x16_obstacles_v1_15p | 0.985 | 0.980 | +0.005 | **3.93** | 10.66 | 2.7× | **0.857** | 0.825 |
| 16x16_obstacles_v1_25p | 0.963 | 0.953 | +0.010 | **3.94** | 13.66 | 3.5× | **0.863** | 0.701 |
| 16x16_room_v1 | 0.916 | 0.977 | **−0.061** | **4.91** | 11.56 | 2.4× | **0.786** | 0.774 |
| **mean** | **0.978** | **0.984** | −0.006 | | | | | |

**Success is a tie. Replanning is 1.7–3.5× lower on all seven maps and path optimality is
better on all seven.** Plan length 3.00±0.01 throughout — nothing won by collapsing to
short plans.

GPT per-seed: 8x8 1.000/1.000, 24x24 1.000/1.000, empty 1.000/0.994, corridors 0.974/0.999,
obstacles_15p 0.985/0.985, obstacles_25p 0.991/0.935, room 0.939/0.893. **Seed spread
reaches 0.056** at this decoder size — looser than the oversized decoder's ±0.015 — so
treat anything under ~0.06 as a tie. That covers every cell except `room_v1`.

**`room_v1` is the only real deficit** (−0.061) and the only map where the smaller decoder
scored *below* the oversized one (0.916 vs 0.945). Unexplained, at both 100 and 500 pairs.

**The MLP's old numbers were understated.** Both cells that finally received a real second
seed improved: corridors 0.982 → 0.999, 24x24 0.973 → 1.000. Every other MLP cell in this
file is still deterministic `seed=123` only and should be read as a lower bound (§11.5).

#### `24x24_empty` at 100 pairs — both arms unstable

| | seed 1 | seed 2 | mean | spread |
|---|---|---|---|---|
| GPT 1,192 | 0.581 | 0.967 | 0.774 | **0.386** |
| MLP 2,466 | 0.924 | 0.731 | 0.828 | **0.193** |

At 0.16% coverage, the lowest in the study, both decoders swing wildly. **Not quotable as a
point estimate** — four or more seeds per arm would be needed. Only the efficiency columns
are stable (GPT 6.88–8.22 vs MLP 10.20–13.42 generations/ep).

### 11.8 The paper (TMLR 12/2025) — obtained 2026-11-27

Fried, Giladi & Katz, *Generative Proto-Sequence: Sequence-Level Decision Making for
Long-Horizon Reinforcement Learning*, TMLR 12/2025.
OpenReview: https://openreview.net/forum?id=fSG2DRHtOg

It has full quantitative results (Table 2: ASR at 100k/500k/1M/1.5M over **5 seeds**;
Table 3: convergence step, PER, SGF). The GitHub README has none — do not conclude from the
repo that no published numbers exist.

#### 11.8.1 Level ranges are PER-MAP. Ours were not.

Paper Table 1. **Every run in this repository used levels 1–14 on every map**, which is the
paper's task only for 8x8.

| environment | paper `[start–max]` | paper test set | paper test optimal path | ours |
|---|---|---|---|---|
| 8x8 | [1–14] | 1000 | 5.31 | **1–14 ✓** |
| 16x16 empty | **[16–26]** | 1000 | 17.98 | 1–14 ✗ |
| 16x16_obstacles_15% | **[20–30]** | **210** | 21.31 | 1–14 ✗ |
| 16x16_obstacles_25% | **[20–30]** | **400** | 21.54 | 1–14 ✗ |
| 16x16_rooms | **[20–30]** | **585** | 21.02 | 1–14 ✗ |
| 16x16_corridors | **[10–30]** | **545** | 13.14 | 1–14 ✗ |
| 24x24 empty | **[20–30]** | 1000 | 23.56 | 1–14 ✗ |
| 24x24_obstacles_15/25% | **[10–20]** | 1000 | 14.73 / 15.11 | not shipped |

This does **not** invalidate RESULTS.md — both arms always got identical data, so every
per-map GPT-vs-MLP comparison stands. It means the *task* is not the paper's, so no number
in §1–§11.7 may be set against a published figure. `j1`/`j2` now take the range as args
11–12 / 5–6.

**One run already matches**: `16x16_room_v1` at levels 20–30 produced a **586**-pair test set
against the paper's **585**.

#### 11.8.2 Use the paper's metric names

| paper | this repo |
|---|---|
| **ASR** (average success rate) | `success` |
| **PER** (path efficiency ratio, `l_opt / l_episode`) | `agent step ratio` |
| **SGF** (sequence generation frequency) | `decoder generations/ep` |

**SGF is the paper's own metric for what §9 calls the headline.** Use ASR/PER/SGF in any
write-up.

#### 11.8.3 Our one paper-protocol cell against the paper's number

`16x16_rooms`, 100 pairs, 1.5M steps, levels 20–30 — our four runs (n=1 each) against the
paper's GPS at 1.5M (5 seeds):

| | ASR | SGF | PER |
|---|---|---|---|
| **paper GPS** (MLP, frozen pretrained) | **0.85 ± 0.07** | 16.27 | 0.68 |
| **paper GPS-E2E** (MLP, end-to-end) | **0.90** | 30.37 | 0.70 |
| ours: MLP frozen | **0.198** | 19.61 | 0.605 |
| ours: MLP e2e | **0.498** | 36.85 | 0.602 |
| ours: GPT 1,192 frozen | 0.616 | 10.94 | 0.590 |
| ours: GPT 1,192 e2e | **0.853** | 8.98 | 0.868 |

**SGF reproduces; ASR does not — AT 1e-4. RESOLVED 2026-12-19: it was the learning rate.**

| frozen MLP, this cell | ASR | SGF | PER | job |
|---|---|---|---|---|
| **paper GPS** (5 seeds) | **0.85 ± 0.07** | **16.27** | **0.68** | — |
| **ours, `actor_lr` 1e-3** | **0.836** | **15.41** | **0.674** | 25584076 |
| ours, 1e-4 (the default) | 0.198 / 0.195 | 19.61 | 0.605 | 24465045 / 25018624 |
| ours, 1e-5 | 0.191 | 16.82 | 0.646 | 25584077 |

ASR inside the paper's error bar, SGF within 5%, PER within 1% — **all three at once**. The
1e-4 cell replicates at 0.198/0.195, so the 0.64 spread is the learning rate, not a seed.
**The paper reproduces.**

**The cost: every run in this repo used 1e-4, both arms, every table.** See §11.10.

The likely cause is hyperparameters, not a structural difference: the paper **grid-searches
per environment** over `actor_learning_rate` [1e-3, 1e-4, 1e-5], `buffer_size` [10000,
50000], `tau` [0.01, 0.005], `actor_target_network_frequency` [10, 100] and
`actor_linear_layers` ["512,32", "512,128,32"], and reports the best (Tables 21–22). We run
one default config. The paper also samples exploration sequences **from the same 400-sequence
PSD pool** (§4.3) — check whether this repo does that before blaming anything else.

Worth noting: **our GPT at 1,192 params end-to-end scores 0.853, close to the paper's own
GPS-E2E 0.90**, while our reproduction of their MLP reaches 0.498. We are not under-performing
the paper's method; we are under-performing it *with their decoder*.

#### 11.8.4 Appendix G is our GPS-vs-GPS-E2E experiment, with the opposite ASR result

The paper ran this comparison (Table 10, single seed) and found **ASR parity** — e.g.
`16x16_rooms` 0.91 vs 0.90, `16x16` 1.00 vs 1.00 — with the trade being **PER vs SGF**:
pre-training gives lower SGF (more temporal abstraction), end-to-end gives higher PER.
Its conclusion: "decoder pre-training is not a fundamental requirement."

Our finding that freezing *costs* 0.24–0.30 ASR at these levels therefore **disagrees with
the paper on success** while **agreeing on the SGF/PER trade**. Given 11.8.3, treat our ASR
gap as a hyperparameter artifact until the grid search is run. The SGF/PER half is reproduced.

> **Not general — see §11.9.** At levels 1–14 freezing *buys* +0.26 to +0.29 on this map, and
> on `obstacles_25p` it costs the GPT 0.110 while buying the MLP 0.249. What freezing does
> depends on where the end-to-end baseline sat, not on the decoder. The −0.24/−0.30 above
> remains the right pair to set against Appendix G, because levels 20–30 is the range the
> paper uses for this map.

#### 11.8.5 The pretraining corpus limits are deliberate and documented

Appendix M.1 states the five constraints exactly as `generate_valid_sequences.py` implements
them: length 1–10, **at most two distinct action types**, **at most one switch**, no opposite
directions, no loops → **400 unique sequences**. Their PSD trains 20,000 epochs to **0.978
exact match / 0.99 per-step**.

So the ≤2-action limit is by design, not an oversight. But §5.1 claims GPS still emits novel
sequences violating those patterns — 11 of 15 sampled, including `[1,2,1,1]` and `[0,0,3,3,0,3]`
(3 distinct actions, multiple switches). **The frozen decoder is not hard-limited to the
corpus's structure**, which weakens the "corpus cannot express 3-direction plans" explanation
in RESULTS.md. Keep the measurement, drop the certainty.

#### 11.8.6 Other facts worth having

- **`max_episode_steps = 75`** and an episode counts as success only under 75 steps
  (Appendix H) — matches ours.
- **Empty-sequence penalty −20** and a hard-coded DOWN action (N.3).
- **Actor `pe_embedding_dim` = 128**, proto-sequence embedding **16-D** — matches ours.
- **GPS vs GPS-D**: GPS uses Gumbel-Softmax, GPS-D argmax + straight-through. Our
  `use_gumble_in_decoder` default True → we are **GPS**, not GPS-D. GPS-D consistently has
  **higher PER, lower SGF** (§4.4.2).
- **§5.5 actor scaling**: smaller actors beat larger ones on simpler maps, larger win on the
  hardest — the same capacity story §11.1 found on the *decoder*, independently.
- **PSD pre-training cost**: 10–15 min on an M1 Max (Appendix F). Ours: 8 min CPU.
- **Limitations the paper states**: dense obstacles in medium mazes hurt GPS (16x16 25% is
  its one loss to DQN/TempoRL); not evaluated on large or continuous action spaces.

#### 11.8.7 The thesis direction is the paper's own stated future work

> "we are considering the creation of a **re-planning component**, and mechanisms that will
> **adapt the maximal length of the generated sequences** based on both available information
> and local environment complexity" — §6

Also §5.4: "**Confidence-conditioned sequence horizons** could allow the decoder to learn to
generate shorter sequences when observation uncertainty is high." And §4.4.2 already frames
GPS as **self-correcting** across decision points (Appendix E: 62.4–99.6% immediate
correction). Adaptive replanning is the paper's named next step, and §11.3's finding that a
pretrained decoder emits 11 distinct plan lengths while end-to-end training pins it to 3.000
is direct evidence for it.

### 11.9 A frozen pretrained decoder compresses success into a band (2026-12-15)

Supersedes the 2026-12-01 version of this section, which read the `room_v1` cell alone as
"the freeze effect flips sign with horizon". A second seed and a second map killed that.

All cells **100 pairs, levels 1–14, 1M steps** unless marked; levels 20–30 is §11.8.3 at 1.5M.

| map | decoder | frozen | e2e | Δ freeze |
|---|---|---|---|---|
| `room_v1` | GPT 1,192 | **0.810** (.827/.792) | 0.520 (.498/.541) | **+0.290** |
| `room_v1` | MLP 2,466 | **0.771** (.746/.796) | 0.507 | **+0.264** |
| `obstacles_25p` | GPT 1,192 | 0.715 | **0.825** | **−0.110** |
| `obstacles_25p` | MLP 2,466 | **0.648** | 0.399 | **+0.249** |
| `room_v1` L20–30 | GPT 1,192 | 0.616 | 0.853 | −0.237 |
| `room_v1` L20–30 | MLP 2,466 | 0.198 | 0.498 | −0.300 |

Jobs 24545029/31, 24659562/63/64/65. **The direction is not a property of the decoder or the
horizon — it is a property of where the end-to-end baseline sat.** Every frozen cell at levels
1–14 lands in **0.648–0.827** regardless of arm or map; the matching e2e cells span
**0.399–0.825**. Freezing lifts what was below that band and caps what was above it. The one
cell where freezing hurts at 1–14 is the only one whose e2e baseline (0.825) was already
inside the band's top.

At levels 20–30 the band sits at 0.198–0.616 and so costs both arms. **Horizon sets the
band's height, not the sign.**

**Mechanism.** The corpus (`generate_valid_sequences.py`, `transitions_left=1`) is 400
straight-line-or-single-L-turn sequences; §11.8.5 confirms the paper's Appendix M.1 specifies
exactly this. A frozen decoder emits only what that taught it, giving both a floor (a
competent prior, worth more than 100 pairs of RL signal from scratch) and a ceiling (no
map-specific adaptation). Band height should then track how much of a typical optimal path a
one-turn plan covers — high at 1–14 steps, low at 20–30. **Test: `transitions_left=2`
(400 → 2,320 sequences) should raise the ceiling, most visibly at 20–30 and on
`obstacles_25p`.** Pretraining is 8 min CPU; the RL runs are the cost.

**Plan length, 4/4.** Every GPT run with a pretrained decoder breaks the 3.000 constant:
3.465 / 3.455 (`room_v1`), 3.353 (`obstacles_25p`), plus the levels-20–30 figures in §11.3.
Every from-scratch GPT run sits at 3.000 ± 0.01, including the matching `room_v1` e2e run at
3.027. Four architecture levers (§11.4) failed to move it at all. **This is the configuration
the replanning thesis should build on** — the only one where the quantity to be made
state-dependent is not pinned before work starts.

**SGF survives freezing, smaller.** GPT vs MLP generations/episode: 7.34 vs 10.36 and 7.91 vs
11.30 (`room_v1`), 7.83 vs 11.96 (`obstacles_25p`) = **1.41–1.53×**, against 1.7–3.5×
end-to-end (§11.7). Consistent with Appendix G: pre-training itself lowers SGF, so less
headroom is left for the architecture.

**WITHDRAWN.** The 2026-12-01 version claimed the GPT beat the MLP in the frozen column
(0.827 vs 0.746). With the second seed in, `room_v1` is **0.810 vs 0.771 = +0.039** and
within-arm spread (0.035, 0.050) is as large as the gap; `obstacles_25p` gives +0.067 at n=1.
Both are under the 0.094 noise floor at 100 pairs (§11.5). **The frozen column is a tie.**
This is the second time a sub-floor gap in this project read as a result at n=1 — see also
rule 1 in §2.

### 11.10 The actor learning rate — a large effect, confined to one regime (2026-12-19)

§11.8.3 reproduces the paper at `actor_learning_rate` **1e-3**, where the repo default and
every run ever launched here used **1e-4**. On that cell the difference is **0.64 ASR**. That
raised the obvious question: if 1e-4 cripples the MLP on one cell, does it do so on the cells
Table 2b rests on?

**Measured, four runs, 2026-12-19. It does not — it does the opposite.**

| map | arm | 1e-4 | 1e-3 | Δ | 1e-3 job |
|---|---|---|---|---|---|
| `obstacles_15p` | MLP | 0.636 | **0.327** | **−0.309** | 25665099 |
| `obstacles_15p` | GPT | 0.957 / 0.978 | **0.979** | ~0 | 25665101 |
| `obstacles_25p` | MLP | 0.399 / 0.468 | **0.277** | **−0.157** | 25665098 |
| `obstacles_25p` | GPT | 0.846 / 0.803 | **0.864** | +0.040 | 25665100 |

100 pairs, levels 1–14, 1M steps, end-to-end from scratch, both arms — the Table 2b
configuration with one variable changed. Both MLP drops clear the 0.094 noise floor.

**The effect reverses with regime:**

| regime | 1e-3 vs 1e-4 |
|---|---|
| frozen pretrained, `room_v1`, levels 20–30, 1.5M | **+0.638** (0.198 → 0.836) |
| end-to-end, obstacles, levels 1–14, 1M | **−0.157 to −0.309** (MLP), ~0 (GPT) |

Four things differ between those rows — decoder mode, map family, level range and budget —
so this does not isolate a cause. What it establishes is that **1e-3 is a fix for the
paper-protocol cell, not a global upgrade**, and that a blanket "use 1e-3" rule is wrong.

**Caveat on the 25p MLP cell.** `25665098` peaked at step 1,000,000 — exactly the budget, so
by rule 6 in §2 its 0.277 is a floor, and 1e-3 may be converging *slower* here rather than to
a worse optimum. `25665099` peaked at 635k and needs no such caveat. The direction is not in
doubt either way.

The paper grid-searches `actor_learning_rate` [1e-3, 1e-4, 1e-5], `buffer_size`
[10000, 50000], `tau` [0.01, 0.005], `actor_target_network_frequency` [10, 100] and
`actor_linear_layers` — 48 configurations per environment, best reported. Every one of this
repo's defaults sits inside that grid (`gps_simplegrid_levels.py:147-230`). We ran one of the
48 points, for both arms, on every map. It happens to be a bad one on at least one map.

**What this does and does not threaten.**

| claim | status |
|---|---|
| §11.8.3 / Table 7 — paper reproduction | **resolved**, reproduces at 1e-3 |
| §11.1 / Table 2b — **GPT wins at 100 pairs** | **SAFE, measured at both rates.** At 1e-3 the margin *widens*: +0.652 (15p), +0.587 (25p) |
| §11.7 / Table 1 — 500-pair tie | probably safe: both arms 0.95–1.00, little headroom for lr. Still unverified at 1e-3. |
| §11.9 / Table 8 — frozen-decoder band | unverified at 1e-3. Frozen is the regime where 1e-3 helped, so this is the one left worth testing. |
| §11.2 — 24x24 solved by decoder size | **safe**: that is a GPT-vs-GPT comparison, same lr both sides |

**The honest framing for a write-up.** Both arms got 1e-4 everywhere, which is internally
fair; the live worry was that it was fair *at a setting that cripples one arm*, which a
reviewer who knows the paper's grid would ask about. That worry is now answered for the cells
it threatened: at 1e-3 the MLP does worse, so 1e-4 was not handicapping it at levels 1–14.
State both regimes, and do not quote the 0.64 figure without saying which cell it came from.

**Lesson for §2's rules, which survives the reversal.** Nothing in this project ever
established that the inherited default config *was* a good config — it went unquestioned
across ~100 runs and four months, and a single 10-hour job would have caught the paper-cell
failure at any point. What changed is the verdict, not the lesson: the default turns out to
be defensible in the regime this repo actually ran in and indefensible in the paper's. Test
an inherited knob — and verify the fix in the regime you intend to use it in, not the one
where you found it.

### 11.6 Tooling added

| script | answers |
|---|---|
| `pretrain_decoder.py` | offline VAE pretraining; reports reconstruction, plan diversity and the **plan-length distribution** |
| `sbatch/p1_pretrain_decoder.sbatch` | the above as a CPU job — no GPU slot. Note the name collides with `p1_full_1m.sbatch` |
| `j1 <map> [weight] [pairs] [steps] [z_all] [n_layer] [n_head] [n_embd]` | args 6–8 are new; defaults 2/4/32 reproduce every prior run |
| `j2 <map> [pairs] [nondeterministic]` | arg 3 is new; **1 is required for a real second seed** |

---

## 12. Phase 1 — closed-loop GPS: end-state monitor (from 2026-12-19)

Task list: [`PHASE1_TASKS.md`](PHASE1_TASKS.md). Implementation log, including every
decision: [`closed-loop-integration.md`](closed-loop-integration.md). §12.1 (T0 open-loop
baselines under noise) is owned by the T0 session and lives on `main`; this branch's §12.3
open-loop row reproduces its test numbers.

### 12.0 Where Phase 1 stands (updated 2027-01-02, T10 complete) — read this first

**What Phase 1 tests.** The plan doc's §4.4, Option A: after each executed action, compare
the actor's embedding of the current state, φ(sₜ) (`Actor.embed`), with a predicted
embedding of where the current plan should end, ĝ (a small head on the frozen decoder), and
replan when the distance has grown past a margin (dₜ > d₀ + m, with warm-up and debounce
guards).

**Setting for every number below** (unless stated): the T0 checkpoints, trained open loop
under action noise 0.25 (random action with prob. 0.25; ≈ 18% of steps actually slip),
actor lr 1e-4, frozen pretrained 1/2/8 decoder, levels 1–14, 100 training pairs, 2 maps ×
2 seeds: `room_v1` = `astral-salad-154`, `still-glitter-156`; `obstacles_25p` =
`divine-leaf-153`, `genial-armadillo-155`. Evaluations on the full 1,000-pair test set at
noise 0.25 unless stated. Open-loop test ASR: **0.576 / 0.632** (`room_v1`), **0.555 /
0.600** (`obstacles_25p`); plans average only **3.15–3.33 actions**.

**Findings, in the order they were established**

| step | question | answer | where |
|---|---|---|---|
| T6 | can a head on the decoder predict where a plan ends (in φ)? | yes, better than "nothing moves": held-out MSE **0.60–0.68×** the ĝ = φ(s₀) baseline | §12.2 |
| T7 | does distance in φ count grid steps? | **no**: Spearman ρ (pairs ≤ 5 steps) **0.15–0.20** vs a 0.7 gate. Best untrained alternative readout 0.69–0.72, probably grid-specific | §12.2 |
| T7b | does any cheap signal detect a real slip? | **no embedding signal does**: AUC **0.48–0.58**, even exact coordinates. Only the grid-specific "revisited a cell" signal is above chance (0.64–0.68) | §12.2b |
| T8 | does the monitor fire with the plan doc's guards (warm-up 2, debounce 2)? | barely (0.21/episode vs ~9 slips): ~3.3-action plans leave no window. Warm-up 0 / debounce 1 is the only usable setting | `PHASE1_TASKS.md` T8 |
| T9 | does replanning at **test time** help a policy trained open loop? | **no**. Monitor: ASR Δ **+0.004** (noise), false alarms at chance. Replan after every action: ASR **−0.05** on all 4. **Perfect slip detector (oracle, diagnostic): +0.008** — so no detector can help at test time here. Plan length unchanged | §12.3 |
| T10 | does **training** with replanning change the policy? | **with a perfect detector yes, with Option A no.** Oracle-trained, tested with the monitor **off**: ASR **0.694 vs T0 0.604** (`room_v1`), **0.678 vs 0.578** (`obstacles_25p`); all 4 seeds above both T0 seeds of their map, SGF lower and PER higher on all 4. Option A-trained: **0.623 vs 0.604, 0.522 vs 0.578**, no gain. Replanning at test adds nothing to any trained policy (±0.03). **Plan length barely moves** (oracle +0.02 / +0.11): prediction not supported | §12.4 |

**The thesis-level reading so far.** On these maps and plan lengths, replanning added at test
time cannot pay: plans are ~3 actions, so a cut saves at most 1–2 stale actions, and the
existing cycle stop already reacts to the worst cases. Separately, Option A's signal does not
detect slips: the bottleneck is the predicted target ĝ and the end-state rule, not the
embedding (even exact coordinates fail with this rule). What remains open is whether an
agent *trained* with replanning available learns a different policy — e.g. **longer plans**,
the T10 prediction recorded before any T9/T10 number (`PHASE1_TASKS.md` T10). T10 tested it
with a perfect detector (upper bound) and with Option A. **Answer (2 maps × 2 seeds per
monitor): training with a perfect slip detector gives a better policy — it succeeds more
often (+0.09 / +0.10) with fewer plan generations, even with the monitor switched off at
test — but not through longer plans. Training with Option A's signal gives nothing**, which
fits its signal not detecting slips (false alarms at chance, in training too). So within
Phase 1, slip detection is the bottleneck, with one confound still open: Option A also cuts
~3× less often than the oracle (random-cut control, §12.4).

**Engineering state.** Every new behaviour is behind a default-off flag. Flag-off runs are
**bit-identical** to `main` for all Phase 1 code, T10 included (three checks: 421, 422 and
421 compared lines). Check scripts in `checks/` all pass (T1 15/15, T3 19/19,
T4 9/9, T5 9/9, T6 12/12, T10a/b buffer 7/7, T10d online head 7/7).

**Open questions / caveats**
- T9's oracle and T10's oracle runs are deliberate, approved diagnostic uses; the oracle is
  never a baseline. The oracle reads the simulator's slip flag (privileged information); the
  policy it trains needs no monitor at test.
- **Open confound in T10:** the oracle cuts ~4 times per finished episode and only after
  slips; Option A cuts ~1.1–1.4 times, ¾ of them without a slip. "Correct cuts" vs
  "frequent cuts" is not yet separated: a random-cut control at the oracle's rate would
  (§12.4, not run).
- No noisy test number in this repo repeats exactly (eval envs reset unseeded); "reproduces"
  means within noise. ASR SE ≈ 0.016 per arm at 1,000 pairs.
- **Longer paths don't give longer plans.** At levels 20–30 (the paper's range, paths 2–3×
  longer), existing noise-free `room_v1` runs plan **3.96** actions (frozen GPT 1,192, job
  24465044; ASR 0.616), 3.0 (end-to-end GPT, pinned) and 1.1–2.5 (MLP runs), vs ~3.3 at
  levels 1–14. The agent chains more short plans instead. So a levels-20–30 repeat of T9
  would very likely give the same answer. The limiter is the decoder's pretraining corpus —
  straight lines and single L-turns only (`RESULTS.md`, "Why the band") — so plans are short
  by construction. **A corpus with two turns per sequence (`transitions_left=2`, 400 → 2,320
  sequences) is the lever for a regime where cutting a plan mid-way can pay** (and for
  adaptive plan length). Proposed next step, not run.

### 12.2 Target head (T6) and BFS check (T7) — development and T0 checkpoints

**Setting.** Development checkpoints only, **not** T0's: frozen pretrained 1/2/8 decoder,
`actor_lr` **1e-4**, levels 1–14, 100 pairs, no noise, seed 123 —
`room_v1` = `sage-dragon-136` (job 24545029), `obstacles_25p` = `young-lion-140`
(job 24659564). Re-measure on the T0 checkpoints before quoting anything here as a Phase 1
result.

**T6 — does the target head beat "nothing moves"?** `fit_target_head.py`, noise-free
open-loop rollouts, sampled plans, 5 per pair; fit on train pairs, scored on val pairs;
only complete plans. Error = ‖ĝ − φ(s_end)‖ (φ = `Actor.embed`, 32-dim).

| map | plans fit / held-out | baseline ĝ = φ(s₀): MSE / median L2 | head `hidden` (spec): MSE / median | head `hidden+start`: MSE / median | best vs baseline (MSE) |
|---|---|---|---|---|---|
| `room_v1` | 3,254 / 4,692 | 0.0028 / 0.202 | 0.0016 / 0.167 | **0.0015 / 0.157** | **0.53×** |
| `obstacles_25p` | 3,563 / 6,470 | 0.0032 / 0.153 | 0.0021 / 0.174 | **0.0020 / 0.157** | **0.63×** |

Jobs 25668819 / 25668820, 617 s / 213 s on CPU.

- **`room_v1` passes** on both measures (median −22%).
- **`obstacles_25p` passes on MSE only.** Its median error (0.157) is *above* the baseline's
  (0.153): the head fixes the large misses (long plans) and does nothing for a typical plan.
- **Target error is about one step's worth of distance** (smoke-run m1 ≈ 0.165 on
  `room_v1`). That bounds how small a deviation T8 can detect — see T7's m1 below.
- The spec head (`hidden` alone) is nearly as good as the residual one at full scale, so
  the 8-dim decoder state does carry the plan's displacement. `hidden+start` was kept on
  both maps.
- ⚠ **Held-out error is below fit error in every row**, and val pairs produce more plans
  per pair (the actor fails more on unseen pairs, so it makes many short plans that are easy
  to predict). The held-out mean is weighted toward failing episodes. Not a leak — fit and
  held-out are disjoint pairs — but don't read the held-out number as "typical plan
  accuracy".

**T7 — does embedding distance count grid steps? No.** `bfs_check.py`, jobs
25677196 / 25677197. 10 val pairs per map (start and goal fixed, agent moved over every free
cell), all cell pairs compared with BFS steps. The gate is Spearman over pairs ≤ 5 steps
apart, the monitor's range (decision logged in `closed-loop-integration.md`).

| | `room_v1` | `obstacles_25p` |
|---|---|---|
| cell pairs | 125,610 | 105,850 |
| **Spearman, ≤ 5 steps** (gate ≥ ~0.7) | **0.201** | **0.161** |
| Spearman, all pairs | 0.192 | 0.124 |
| m1 = median L2 at 1 step | 0.1275 | 0.1477 |
| m2 = median L2 at 2 steps | 0.1719 | 0.1945 |
| median L2 keeps growing until | 8 steps (plateau ≈ 0.24–0.25) | 12 steps (plateau ≈ 0.33) |
| target error ‖ĝ − φ(s_end)‖, median | 0.152 = **1.19 × m1** | 0.157 = **1.06 × m1** |
| baseline ‖φ(s₀) − φ(s_end)‖, median | 0.186 = 1.46 × m1 | 0.154 = 1.04 × m1 |

Median L2 by steps, `room_v1`: 0.127, 0.172, 0.202, 0.219, 0.230, 0.236, 0.240, 0.241 (1–8).
`obstacles_25p`: 0.148, 0.194, 0.221, 0.242, 0.259, 0.280, 0.292, 0.303 (1–8).

- **Gate: FAIL on both maps**, far from the line (0.20 / 0.16 against 0.7). Per T7's rule:
  the temporal-distance term (doc 4.3) comes before T8.
- **The distance does grow with steps on average** (medians are monotone), but individual
  pairs barely follow that order. **One step already covers half the range** (m1 ≈ 0.5 ×
  plateau), so a 1-step and a 6-step pair are often indistinguishable. The actor's last
  hidden layer encodes what the policy needs, not how far apart two cells are.
- **For the monitor:** a 1-step slip moves φ by ≈ m1, while the target alone is off by
  1.1–1.2 × m1. On `obstacles_25p` the head doesn't beat "nothing moves" at the median.
  A margin of 1–2 × m1 would fire mostly on target noise.
- Caveat: development actors at lr 1e-4, not T0's. A gap this size, on both maps, is
  unlikely to close with a better-trained actor, but re-measure on T0 before quoting.

**T6 + T7 on the T0 checkpoints** (lr 1e-4, trained under noise 0.25, §12.1). Same scripts,
collection noise-free. Jobs 25788115 and 25788547–49.

| checkpoint | map, seed | head held-out MSE vs φ(s₀) baseline | ρ (≤ 5 steps), φ = `h3_32` euclid |
|---|---|---|---|
| `astral-salad-154` | `room_v1` #1 | 0.68× | 0.17 |
| `still-glitter-156` | `room_v1` #2 | 0.60× | 0.18 |
| `divine-leaf-153` | `obstacles_25p` #1 | 0.65× | 0.15 |
| `genial-armadillo-155` | `obstacles_25p` #2 | 0.64× | 0.20 |

Same picture as the development actors: the head beats the baseline on all four, and the
embedding does not count steps. **Training under noise does not change it.**

**Sweep: does any other readout of the actor count steps?** `bfs_check.py --sweep`, every
readout × {Euclidean, cosine}, same cell pairs. ρ over pairs ≤ 5 steps; gate ≥ ~0.7.
Jobs 25788541–46. Full tables in `runs/<run>/bfs_sweep/layers.csv`.

| readout | `room_v1`: dev / T0 #1 / T0 #2 | `obstacles_25p`: dev / T0 #1 / T0 #2 |
|---|---|---|
| `pos_agent` (fixed sinusoidal encoding of the agent's cell) | 0.94 / 0.94 / 0.94 | 0.92 / 0.92 / 0.92 |
| `h1_512`, cosine (best learned) | 0.55 / 0.51 / 0.50 | 0.49 / 0.46 / 0.48 |
| `cnn+pos`, cosine | 0.45 / 0.44 / 0.49 | 0.48 / 0.48 / 0.52 |
| `h3_32`, euclid (= φ, part 1) | 0.20 / 0.17 / 0.18 | 0.16 / 0.15 / 0.20 |

- **No learned readout passes.** The best, `h1_512` with cosine, reaches 0.46–0.55: about
  2.5× the current φ, still well short of 0.7.
- **`pos_agent` passes but is not learned.** Its ρ is identical on every checkpoint of a map
  because it is a fixed function of the agent's (row, col). It counts straight-line distance
  rather than steps (it can't see walls; all-pairs ρ 0.80 / 0.76) and has no Atari
  counterpart. It is usable only as a grid-only reference, near the oracle in plan doc §4.6.
  `cnn+pos` contains it, which flatters `cnn+pos` relative to plain `cnn` (ρ ≈ 0.17 in
  the smoke run).
- **Cosine beats Euclidean on every readout**, by 0.05–0.15.
- **Distance information fades with depth** through the learned layers: h1 > h2 > h3 > z.
- **Round-1 verdict: other readouts and cosine alone do not fix T7.** The remaining routes
  are a learned temporal-distance term (plan doc §4.3), or a different signal that doesn't
  need a step-counting embedding (for example critic surprise).

**Sweep, round 2: untrained transforms** (jobs 25788861–66, `runs/<run>/bfs_sweep2/`). Added
pre-activation readouts (`h<i>pre`) and distances L1, z-Euclid and z-cosine (`z-` = z-score
each feature dimension over the episode's cells first). **Selection rule: the winner is
picked on the 2 dev checkpoints only, then confirmed unchanged on the 4 T0 ones.**

| `h1pre_512`, z-cosine | dev | T0 #1 | T0 #2 |
|---|---|---|---|
| `room_v1`, ρ ≤ 5 steps / all | 0.696 / 0.688 | 0.721 / 0.747 | 0.692 / 0.757 |
| `obstacles_25p`, ρ ≤ 5 steps / all | 0.649 / 0.552 | 0.691 / 0.604 | 0.688 / 0.653 |

- **Best learned readout on both dev checkpoints, and it holds on T0: ρ (≤ 5) 0.69–0.72**,
  right at the ~0.7 gate. That's up from 0.46–0.55 (round 1) and 0.15–0.20 (φ). All-pairs ρ
  also rises to 0.55–0.76. Both the pre-activation and the z-scoring contribute
  (`h1_512` z-cosine: 0.63–0.69; `h1pre_512` cosine without z: 0.50–0.65).
- ⚠ **Probably grid-specific.** `h1pre` is a linear function of the heads' input, which
  includes the agent's coordinate encoding (`pos_agent`, ρ 0.94). Standardising lets that
  component show through. That's a legitimate learned layer on the grid, but Atari has no
  such input, so this is not evidence the approach transfers.
- ⚠ **The z-score statistics were computed over all cells of each episode.** A real monitor
  has to fix them once from rollouts. Re-measure with fixed statistics before treating 0.7
  as reached.
- `cnn` z-cosine is high locally (0.51–0.68) but ~0 over all pairs, so it's unreliable.
  `pos_agent` stays the grid-only reference (0.92–0.94).

### 12.2b T7b — which signal actually detects a slip? (none of the embedding signals)

T7's ρ is a proxy. `slip_check.py` measures the real question: on **open-loop rollouts under
noise 0.25** (val pairs, 3 episodes per pair, bare env), does a signal rise after a real
slip? The label at each step where the monitor could act is "a slip has happened since this
plan started". Embedding signals are dₜ − d₀ to a target head fitted in each space (T6 code,
noise-free train rollouts; z-score statistics fixed from those rollouts). Jobs: one per
checkpoint, ~8–12k monitor steps each, 28–32% of them post-slip.

| signal | AUC: `room_v1` dev / T0 #1 / T0 #2 | AUC: `obstacles_25p` dev / T0 #1 / T0 #2 |
|---|---|---|
| `revisits` (cycle signal) | **0.682 / 0.637 / 0.642** | **0.677 / 0.646 / 0.647** |
| `h1_cos` | 0.575 / 0.499 / 0.545 | 0.542 / 0.540 / 0.542 |
| `h1_z` | 0.561 / 0.507 / 0.552 | 0.535 / 0.542 / 0.542 |
| `h1pre_z` (T7 sweep best) | 0.531 / 0.522 / 0.555 | 0.525 / 0.544 / 0.541 |
| `pos_agent` (exact coordinates) | 0.562 / 0.518 / 0.547 | 0.547 / 0.529 / 0.526 |
| `phi` (current φ) | 0.520 / 0.486 / 0.507 | 0.495 / 0.487 / 0.500 |
| `phi_cos` | 0.504 / 0.480 / 0.499 | 0.478 / 0.495 / 0.501 |
| `surprise` (critic) | 0.519 / 0.510 / 0.492 | 0.528 / 0.517 / 0.502 |

`revisits` at ≥ 1: catches 48–58% of post-slip steps, with 12–29% false alarms on clean steps.

- **Every embedding signal is near chance (AUC 0.48–0.58), including `pos_agent`**, the
  exact coordinate encoding that counts steps almost perfectly (ρ 0.94). **So the
  embedding is not the bottleneck**: with this rule, a perfect geometry doesn't catch slips
  either. The weak link is the **target** (ĝ, whose error is ~1 step's worth on ~3-action
  plans) and/or the **rule** (dₜ − d₀ against the plan's end, pooled over t).
- The T7 sweep's gain (`h1pre_z`, ρ 0.7) **does not turn into detection**: 0.52–0.56.
- **The critic doesn't register slips** (`surprise` 0.49–0.53).
- **Best signal: `revisits`** (0.64–0.68). It's grid-specific and weak, but the only one
  clearly above chance.
- **Oracle-target diagnostic (built; smoke run only, job 25819181, a few pairs — indicative,
  not a result).** With ĝ replaced by the embedding of the plan's *true* intended end state
  (`<emb>@end*`), AUC rose to **0.73–0.88**, against 0.43–0.64 with the head's ĝ. So the
  **target head is a large part of the problem**, and even a perfect target leaves the
  end-state rule short of perfect. (`<emb>@step*` scores 1.0 by construction — a sanity row,
  not evidence.) The full 6-checkpoint run was not done; T9's oracle arm (§12.3) answered the
  more decisive question instead.

### 12.3 T9 — eval-time closed loop on the T0 checkpoints (2026-12-23)

`sbatch/r1_eval_monitor.sbatch`, one job per T0 checkpoint (25823178–81 on CPU, finished
on GPU as 25832652–55; arms run on CPU and GPU are mixed, which is negligible next to the
unseeded eval noise). Frozen T0 actor and critic, frozen 1/2/8 decoder. **1,000 test pairs,
noise 0.25**, stochastic pass. Each arm is an independent eval sample: the ASR SE is ≈ 0.016
per arm and ≈ 0.022 for a difference between two arms.
`room_v1` = astral-salad-154 / still-glitter-156; `obstacles_25p` = divine-leaf-153 /
genial-armadillo-155.

**ASR** (Δ = arm − open loop)

| arm | astral | still | divine | genial | mean Δ |
|---|---|---|---|---|---|
| open loop | 0.576 | 0.632 | 0.555 | 0.600 | — |
| every_k1 | 0.550 | 0.571 | 0.474 | 0.569 | **−0.050** |
| embA m1 w0 d1 (fires most) | 0.625 | 0.645 | 0.547 | 0.622 | +0.019 |
| embA, mean of all 8 cells | 0.593 | 0.627 | 0.538 | 0.619 | +0.004 |
| embA m2 w2 d2 (fires least) | 0.584 | 0.623 | 0.530 | 0.605 | −0.005 |

**SGF / PER / replans per finished episode / false-alarm share**

| arm | SGF (4 ckpts) | PER (4 ckpts) | replans/f | FA share |
|---|---|---|---|---|
| open loop | 11.93 / 11.33 / 11.85 / 11.41 | .316 / .349 / .327 / .354 | 0 | — |
| every_k1 | 32.56 / 29.19 / 31.55 / 29.74 (×2.6–2.7) | .333 / .383 / .332 / .357 | 27–31 | **0.81–0.82** |
| embA m1 w0 d1 | 12.59 / 12.04 / 13.14 / 12.56 | .322 / .353 / .320 / .337 | 1.3–1.7 | 0.71–0.76 |
| embA m1 w0 d2 | 12.18 / 11.37 / 11.96 / 11.78 | .315 / .341 / .336 / .346 | 0.31–0.57 | 0.66–0.74 |
| embA m1 w2 d1 | 12.26 / 11.61 / 11.70 / 11.74 | .317 / .341 / .351 / .340 | 0.32–0.47 | 0.56–0.67 |
| embA m1 w2 d2 | 11.69 / 11.47 / 12.01 / 11.89 | .315 / .337 / .332 / .334 | 0.18–0.25 | 0.62–0.71 |
| embA m2 w0 d1 | 12.32 / 11.78 / 11.89 / 12.05 | .314 / .337 / .336 / .330 | 0.42–0.77 | 0.70–0.80 |
| embA m2 w0 d2 | 11.99 / 11.11 / 11.75 / 11.76 | .314 / .356 / .345 / .328 | 0.07–0.21 | 0.64–0.67 |
| embA m2 w2 d1 | 11.84 / 11.59 / 11.92 / 12.20 | .333 / .339 / .325 / .327 | 0.11–0.19 | 0.53–0.68 |
| embA m2 w2 d2 | 11.60 / 10.86 / 11.87 / 11.67 | .327 / .360 / .340 / .343 | 0.04–0.12 | 0.58–0.67 |

Plan length (generated valid actions): 3.29 / 3.33 / 3.18 / 3.15 open loop; **every arm
within ±0.06 of its checkpoint's open loop**, every_k1 included. Slips 8.5–10.1 per episode
in all arms.

**Reading**

- **Open loop reproduces T0** (`astral`/`still`/`divine` checked against §12.1 earlier;
  `genial` 0.600 still to put next to §12.1 at merge).
- **Replanning after every action lowers ASR on all four checkpoints** (−0.026, −0.061,
  −0.081, −0.031; two of them > 2.5 SE). It costs SGF ×2.6–2.7, and PER barely moves
  (+0.003 to +0.034). Maximal feedback, then, does not straighten paths for a policy trained
  open loop, and it costs success. Cause not established. Candidates: the actor/critic
  were trained to pick ~3-action plans, so taking only each plan's first action is
  off-distribution use; and the test eval's cycle stop, which only acts inside a plan, can't
  act on 1-action plans. The step budget (75) is the same in every arm.
- **The embedding monitor changes nothing measurable.** Its ASR deltas are inside the noise
  and average +0.004 over all 32 cells. The best cell (m1 w0 d1, +0.019 mean) is the one most
  exposed to selection among 8 and doesn't separate from noise. SGF rises by about one
  generation per replan, so a replan buys no later saving. PER shows no pattern.
- **It doesn't detect slips.** A false alarm is a cut with no slip since the plan started.
  every_k1 calibrates chance: 0.816 → per-step slip probability ≈ 0.18, so chance after n
  actions ≈ 0.816ⁿ (n = 1: 0.82, 2: 0.67, 3: 0.54, 4: 0.44). Every embA cell is **at or
  above** the chance for its earliest possible firing step (w0 d2 ≥ 0.64 against ≤ 0.67;
  w2 d2 ≥ 0.58 against ≤ 0.44). This is a lower-bound comparison: the cycle stop removes some
  slipped plans first, which pushes the true chance up. So "no better than chance" is safe;
  "worse than chance" is not claimed. It agrees with T7b (AUC 0.48–0.58, §12.2b).
- **Plan length is unchanged**, as predicted for T9 (PHASE1_TASKS T10 note). The T10
  prediction (it rises when *trained* with a monitor) is untouched by this.
- **T9's question** ("at what margin does ASR rise over open loop, at what cost?") has the
  answer **none, at any margin or guard tested**. The cost is up to +1.3 SGF (m1 w0 d1).

**What this does and doesn't rule out.** It rules out an eval-time gain from Option A with
the T6 head on these checkpoints. Because every_k1 *loses* ASR, it also suggests that more
replanning per se is not free for an open-loop-trained policy. It does **not** tell whether
a *correct* detector would help at eval time: every_k1 replans 5× more often than there are
slips. The direct test is one oracle arm (`oracle_slip`, w0 d1) on the four checkpoints,
diagnostic only (§12.2b, PHASE1_TASKS dev notes). If even the oracle can't raise ASR at eval
time, a better signal can't either, and the closed-loop gain has to come from training with
the monitor (T10).

**Oracle arm (25838063–66, diagnostic only, not a baseline).** `oracle_slip`, warm-up 0,
debounce 1: replans right after every real slip (the env's true flag), i.e. a perfect slip
detector.

| | astral | still | divine | genial | mean Δ |
|---|---|---|---|---|---|
| ASR open loop | 0.576 | 0.632 | 0.555 | 0.600 | — |
| ASR oracle | 0.577 | 0.636 | 0.540 | 0.641 | **+0.008** |
| SGF open → oracle | 11.93 → 13.74 | 11.33 → 13.35 | 11.85 → 13.26 | 11.41 → 13.37 | +1.8 |
| PER open → oracle | .316 → .321 | .349 → .342 | .327 → .350 | .354 → .342 | ±0.02 |
| replans / FA per finished ep | 4.47 / 0 | 4.39 / 0 | 4.13 / 0 | 3.99 / 0 | |

- **Wiring confirmed at full scale:** 0 false alarms on all four.
- **A perfect slip detector doesn't raise ASR at eval time** (+0.001, +0.004, −0.015,
  +0.041; only `genial` beyond 1 SE·√2, and it's one of four). It costs +1.8 SGF and doesn't
  move PER.
- **So no detector can give an eval-time gain on these checkpoints.** Improving the
  embedding signal (target head, cosine readout, Option B) cannot fix T9's result. The
  likely reason: plans are ~3.2 actions, so a cut after a slip saves at most 1–2 stale
  actions, and the test eval's cycle stop already catches the worst ones. The failures that
  remain are not mid-plan slips the policy fails to react to.
- What's left for closed loop to change is the **policy**: an actor trained with replanning
  available may choose differently, e.g. longer plans (the T10 prediction). That's a
  training-time question, not an eval-time one.

### 12.4 T10 — training with the monitor on (complete, 2027-01-02)

**Question.** T9 showed no detector helps a policy *trained* open loop. Does a policy trained
**with** replanning available behave differently — in particular, does it choose **longer
plans** (prediction recorded 2026-12-23, `PHASE1_TASKS.md` T10)?

**Runs** (`sbatch/r2_train_monitor.sbatch`): T0's exact training config (noise 0.25, lr 1e-4,
frozen 1/2/8 decoder, levels 1–14, 100 pairs, 1M steps) plus one change, the monitor, with
guards warm-up 0 / debounce 1. 2 monitors × 2 maps × 2 seeds:
- **oracle** (`oracle_slip`, diagnostic upper bound): replans right after every real slip.
  Jobs 26194771–74.
- **embedding_a** (Option A, the real method): target head trained **online** alongside the
  actor (the actor's φ changes during training, so a head fitted once would go stale); margin
  = 1 × m1 (one step's distance in φ, re-estimated from replay batches). Jobs 26194775–78.

**What had to change in training (all verified):** the monitor now also cuts plans in
training rollouts (T10a), and a cut plan is stored in the replay buffer as only the actions
that actually ran, with their own latent (T10b) — otherwise the critic would learn values for
actions never executed. Checks: buffer 7/7 (0 of 1,955 entries store an un-run action outside
episode-ending plans), online head 7/7 (loss 0.0023 → 0.0005, never fires before it is
trained).

**Evaluation plan (T10f, `sbatch/r3_eval_trained.sbatch`).** Each run's own final test is
"trained with, tested with". T10f adds, per checkpoint, the monitor-**off** test (did the
*policy* change, vs T0's open loop?) and, for embedding runs, a head refitted on the best
actor plus an oracle diagnostic. Read per map, two seeds as a pair: plan length first (seed
spread 0.013–0.026), then SGF/PER, then ASR.

**How to read the pair of monitors.** Oracle helps, embedding doesn't → slip detection is the
bottleneck (work on the signal / Option B). Neither helps → closed-loop replanning doesn't pay
in this regime. Both alike → the effect comes from cutting plans, not detecting slips (a
random-cut control would be needed).

**Timing.** The GPU cap is currently 2 jobs per user (set by the cluster admin; it was 5 until
2026-12-20). Runs take ~7.5 h each (like T0). Order: oracle `room_v1`
(`avid-sun-157`, `spring-elevator-158`; done ~18:00 2026-12-29), then embedding `room_v1`
(~02:00 2026-12-30), then oracle and embedding `obstacles_25p`. *(Actual: embedding runs took
~16.5 h each, not 7.5 h — see below; all 8 runs and their evaluations finished by
2026-12-31. At the 2026-12-30 meeting only the oracle `room_v1` pair was complete.)*

**Results so far (2026-12-29 evening): oracle, `room_v1`, both seeds.**
`avid-sun-157` (26194771, 7.02 h, best val step 755k) and `spring-elevator-158` (26194772,
6.92 h, best val step 420k); 0 tracebacks; neither cut short. "Own test" = the run's final
test, 1,000 pairs, noise 0.25, oracle on (stochastic pass).

| `room_v1`, seeds #1 / #2 | ASR | SGF | PER | plan length | replans / FA per finished ep |
|---|---|---|---|---|---|
| T0 policy, open loop (§12.3) | 0.576 / 0.632 | 11.93 / 11.33 | .316 / .349 | 3.29 / 3.33 | — |
| T0 policy + oracle at test only (T9, §12.3) | 0.577 / 0.636 | 13.74 / 13.35 | .321 / .342 | 3.31 / 3.33 | 4.47 / 0 · 4.39 / 0 |
| **trained with oracle, oracle at test (T10)** | **0.730 / 0.666** | **12.40 / 12.86** | **.373 / .364** | 3.36 / 3.30 | 4.24 / 0 · 4.18 / 0 |
| **trained with oracle, monitor OFF at test (T10f)** | **0.726 / 0.662** | **10.92 / 10.87** | **.355 / .358** | 3.36 / 3.31 | — |

- **ASR rises when the oracle is available in training:** mean 0.698 vs 0.607 with the same
  oracle at test time only (+0.09); both T10 seeds are above both T0 seeds. But it is 2 seeds
  per side and +0.09 is at this project's between-seed noise floor at 100 training pairs
  (0.094) — **suggestive, not established**. `obstacles_25p` and the monitor-off test decide.
- **PER rises (+0.04 mean) and SGF falls (−0.9 vs T9's oracle arm):** more direct paths with
  fewer plan generations, on the axes T0 found 10–100× more stable than ASR across seeds.
- **Plan length does not rise** (3.36 / 3.30 vs 3.29 / 3.33). **The T10 prediction is not
  supported so far**: the policy uses replanning without choosing longer plans.
- Wiring as expected: 0 false alarms, ~4.2 oracle replans per finished episode; slips per
  episode 7.8 / 8.4 (T0: 9.4 / 8.6), fewer because episodes are shorter.
- **The gain is in the policy itself, not in replanning at test time** (T10f, monitor-off
  test, jobs 26222055/57, 0.12 / 0.15 h on CPU). With the oracle switched **off**, the
  oracle-trained policy scores **0.726 / 0.662** — the same as with it on (0.730 / 0.666) —
  against T0's open loop **0.576 / 0.632** (mean **0.694 vs 0.604, +0.09**). It also needs
  fewer plan generations than T0 (SGF **10.92 / 10.87** vs 11.93 / 11.33, both seeds below
  both T0 seeds) and takes slightly more direct paths (PER .355 / .358 vs .316 / .349).
  Switching the oracle on at test adds nothing on top (as in T9).
- **Reading.** Replanning during *training* produced a better *open-loop* policy — one that
  needs no monitor when deployed. Candidate mechanisms (not tested): cut plans give the replay
  buffer more transitions from post-slip states, and recovering from slips gets more training
  episodes to the goal (more reward signal). Note the oracle used here only in training reads
  the simulator's slip flag — privileged information that is available in simulation and not
  needed at test time. Same caveat as above: 2 seeds, +0.09 is at the noise floor; the
  `obstacles_25p` pair and the embedding runs are the test.

**Full results: all 8 runs (2027-01-02).**

| map | monitor | run (job) | hours | best val step |
|---|---|---|---|---|
| `room_v1` | oracle | `avid-sun-157` (26194771) / `spring-elevator-158` (26194772) | 7.02 / 6.92 | 755k / 420k |
| `room_v1` | embedding_a | `different-sea-159` (26194775) / `amber-terrain-160` (26194776) | 16.69 / 16.26 | 480k / 390k |
| `obstacles_25p` | oracle | `wobbly-waterfall-163` (26194773) / `cerulean-wind-164` (26194774) | 6.86 / 6.87 | 805k / 725k |
| `obstacles_25p` | embedding_a | `flowing-plasma-161` (26194777) / `autumn-monkey-162` (26194778) | 16.56 / 16.99 | 400k / 350k |

0 tracebacks in all r2 and r3 logs (one transient wandb 503 retry in 26194776). None cut
short (best val step ≤ 81% of the 1M budget). Embedding runs take ~2.4× as long: Python
loops in the online target head (speed only; vectorising them is a pending fix). T10f
evaluations: 26222055/57 (oracle `room_v1`), 26221959/60 (oracle `obstacles_25p`),
26221961/62 (embedding `room_v1`), 26221963/65 (embedding `obstacles_25p`). All numbers:
1,000 test pairs, noise 0.25, stochastic pass; seeds #1 / #2 in the order of the run table.

**Table A — did training change the policy? Monitor OFF at test** (T10f `open_loop`),
against T0's open loop (§12.3). Mean ASR in brackets.

| map | policy | ASR | SGF | PER | plan length |
|---|---|---|---|---|---|
| `room_v1` | T0 (trained open loop) | 0.576 / 0.632 (0.604) | 11.93 / 11.33 | .316 / .349 | 3.29 / 3.33 |
| | trained with oracle | **0.726 / 0.662 (0.694)** | **10.92 / 10.87** | **.355 / .358** | 3.36 / 3.31 |
| | trained with embedding_a | 0.669 / 0.576 (0.623) | 12.54 / 11.98 | .329 / .318 | 3.09 / 3.32 |
| `obstacles_25p` | T0 (trained open loop) | 0.555 / 0.600 (0.578) | 11.85 / 11.41 | .327 / .354 | 3.18 / 3.15 |
| | trained with oracle | **0.702 / 0.653 (0.678)** | **10.82 / 10.13** | **.357 / .376** | 3.28 / 3.27 |
| | trained with embedding_a | 0.500 / 0.543 (0.522) | 11.86 / 11.25 | .338 / .349 | 3.12 / 3.16 |

**Table B — does replanning at test help the trained policy?** ASR per arm; replans /
false alarms per finished episode for the policy's own monitor. "Own test" = the r2 run's
final test (best actor; for embedding runs, with the online head as training left it).

| map | policy | monitor off | own monitor at test | oracle at test (diagnostic) | replans / FA per fin. ep |
|---|---|---|---|---|---|
| `room_v1` | oracle-trained | 0.726 / 0.662 | 0.730 / 0.666 (own test) | = own monitor | 4.24 / 0 · 4.18 / 0 |
| | embedding-trained | 0.669 / 0.576 | refit 0.646 / 0.559; own test 0.640 / 0.565 | 0.638 / 0.542 | refit 1.22 / 0.89 · 1.07 / 0.81 |
| `obstacles_25p` | oracle-trained | 0.702 / 0.653 | 0.699 / 0.639 (own test) | = own monitor | 3.97 / 0 · 4.13 / 0 |
| | embedding-trained | 0.500 / 0.543 | refit 0.505 / 0.553; own test 0.483 / 0.545 | 0.504 / 0.571 | refit 1.35 / 1.00 · 1.32 / 0.94 |

**Reading.**
- **The oracle-training gain replicates on the second map.** Monitor off, ASR +0.09
  (`room_v1`) and +0.10 (`obstacles_25p`) over T0. Each mean difference is about the size of
  the 0.094 between-seed floor, but the sign holds for 4 of 4 seeds (every oracle-trained
  seed beats both T0 seeds of its map) and for 2 of 2 maps, and the stable axes agree: SGF is
  lower on all 4 (10.1–10.9 against 11.3–11.9), PER higher on all 4. **Replicated across maps;
  still 2 seeds per cell.**
- **Training with Option A gives nothing.** ASR +0.019 on `room_v1` (noise) and −0.056 on
  `obstacles_25p` (both seeds below both T0 seeds, but within the floor: not established as
  harm). SGF and PER no better than T0.
- **Replanning at test time adds nothing to any trained policy.** Every arm is within ±0.03
  of its own monitor-off number, including the oracle on embedding-trained policies (−0.03,
  +0.02). Same as T9 on the open-loop policies.
- **Option A's signal doesn't detect slips in T10 either.** False-alarm share 0.72–0.77 of
  all cuts (refit and online heads alike), at the chance level measured in T9. On
  `amber-terrain-160` the final online head fires much less at test (0.21 replans per
  finished episode) than the refitted head (1.07), with the same ASR.
- **Plan length: prediction not supported.** Oracle-trained +0.02 (`room_v1`) and +0.11
  (`obstacles_25p`); embedding-trained −0.10 and −0.03. The +0.11 is larger than the seed
  spread (0.013–0.026) but on one map only, and tiny next to the 6.7 actions the decoder can
  emit. The better policy is better without choosing longer plans.
- **Against the three cases above: "oracle helps, embedding doesn't" → slip detection is the
  bottleneck**, with one confound. Option A also cuts ~3× less often (1.1–1.4 against ~4 per
  finished episode), and ¾ of its cuts are on plans with no slip. So these runs can't yet tell
  whether the oracle's gain comes from cutting *at the right moment* or from cutting *often*.
  **Next control (not run): random cuts at the oracle's rate** (cut after each action with
  probability ≈ 0.18, the slip rate; needs a small `random_p` signal in `monitor.py`; 2 maps ×
  2 seeds, ~7 h each). Random matches the oracle → the gain is from cutting, and detection
  doesn't matter. Random matches T0 / Option A → the information matters, and a better slip
  signal (Option B, or the `revisits` signal, AUC 0.64–0.68) is the way forward.
- Side note: embedding runs reach their best validation earlier (350–480k) than oracle runs
  (420–805k).
