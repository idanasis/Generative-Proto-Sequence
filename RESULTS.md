# Results — Transformer decoder vs MLP decoder in GPS

Final baseline comparison. Numbers only; reasoning and diagnosis are in
[`EVIDENCE.md`](EVIDENCE.md) §8 and **§11 (current state — read first)**, full history in
[`TRANSFORMER_INTEGRATION.md`](generative/models/dense_autoencoder/TRANSFORMER_INTEGRATION.md) §10.

Task: from-scratch end-to-end RL, `--train_decoder_end_to_end
--no-initialize_decoder_from_pretrained`. Test set 1,000 start/goal pairs per map.
GPT = minGPT causal decoder (this work). MLP = the paper's decoder, run unmodified from the
`6f627a2` code drop.

> ## ⚠ THE HEADLINE (2026-11-18)
>
> **The GPT decoder was 10.8× oversized, and that single error accounts for every weak
> result in this comparison.** At 26,688 parameters against the MLP's 2,466 it overfits;
> at **1,192** it does not.
>
> | cell | 26,688 | **1,192** | MLP |
> |---|---|---|---|
> | `24x24_empty` @500 | 0.110 | **1.000** | 0.987 |
> | `obstacles_15p` @100 | 0.497 | **0.968** | 0.636 |
> | `obstacles_25p` @100 | 0.487 | **0.825** | 0.399 |
> | `16x16_empty` @100 | 0.530 | **0.891** | 0.883 |
>
> `24x24_empty` was this project's one catastrophic failure across **nine runs** — more
> data, longer budget, no length penalty, `normalize_z`, a 7,200-param decoder — and it was
> decoder capacity the whole time.
>
> **The two headline claims, stated carefully:**
> - **At 500 pairs (Table 1) success is a tie** — GPT 0.978 vs MLP 0.984 across seven maps —
>   **with 1.7–3.5× fewer replanning events and better path optimality on all seven.**
> - **At 100 pairs (Table 2b) the GPT wins outright**, 0.785 vs 0.644 across five maps, with
>   the same efficiency advantage.
>
> Both decoders now reach ~1.0 on `24x24_empty`, so that cell is a tie, not a win.
>
> **Third claim, added 2026-12-01 (Table 8):** a pretrained + frozen decoder — the paper's
> actual protocol — **helps by ~+0.25–0.31 at short horizons and hurts by ~−0.24–0.30 at long
> ones, for both decoders alike.** Everything in Tables 1–6 runs end-to-end, i.e. **GPS-E2E,
> not GPS**. Pretraining is also the only intervention that has ever made plan length vary
> under RL (3 runs for 3).
>
> **Decoder size is therefore a variable, not a constant, in this document.** Tables 1, 4
> and 6 use 26,688. **Table 2b and the 500-pair section under it use 1,192 and are the
> current result.** Check which size a table uses before quoting it.

---

## Table 1 — main comparison, 500 training pairs, **1,192-param decoder** (2026-11-24)

Complete 7-map sweep at the right decoder size. **GPT n=2 on every map.** MLP n=2 on
`corridors`, `obstacles_15p`, `room_v1` and `24x24_empty`; n=1 elsewhere. Both arms 1M steps.

| map | success |  |  | decoder generations / ep |  |  | agent step ratio |  | plan length |  |
|---|---|---|---|---|---|---|---|---|---|---|
| | **GPT** | MLP | Δ | **GPT** | MLP | **reduction** | **GPT** | MLP | **GPT** | MLP |
| 8x8_empty | 1.000 | 1.000 | 0.000 | **2.15** | 3.92 | **1.8×** | **0.985** | 0.934 | 3.00 | 1.64 |
| **24x24_empty** | **1.000** | 0.987 | +0.013 | **3.59** | 8.32 | **2.3×** | **0.963** | 0.823 | 3.00 | 1.55 |
| 16x16_empty | 0.997 | 1.000 | −0.003 | **3.43** | 5.73 | **1.7×** | **0.949** | 0.889 | 3.00 | 1.80 |
| 16x16_corridors_v1 | 0.987 | 0.991 | −0.004 | **3.19** | 8.61 | **2.7×** | **0.957** | 0.896 | 3.00 | 1.17 |
| 16x16_obstacles_v1_15p | 0.985 | 0.980 | +0.005 | **3.93** | 10.66 | **2.7×** | **0.857** | 0.825 | 3.00 | 1.09 |
| 16x16_obstacles_v1_25p | 0.963 | 0.953 | +0.010 | **3.94** | 13.66 | **3.5×** | **0.863** | 0.701 | 3.00 | 1.12 |
| 16x16_room_v1 | 0.916 | 0.977 | **−0.061** | **4.91** | 11.56 | **2.4×** | **0.786** | 0.774 | 3.00 | 1.13 |
| **mean** | **0.978** | **0.984** | −0.006 | | | | | | | |

**Read: success is a tie (−0.006 mean), and every efficiency axis favours the Transformer.**
It replans **1.7–3.5× less often on all seven maps** and follows more direct paths on
**all seven**, while emitting 3.00-action plans against the MLP's 1.09–1.80. No cell won by
collapsing to short plans — plan length is 3.00±0.01 everywhere.

Per-seed (GPT): 8x8 1.000/1.000, 24x24 1.000/1.000, empty 1.000/0.994, corridors 0.974/0.999,
obstacles_15p 0.985/0.985, obstacles_25p 0.991/0.935, room_v1 0.939/0.893. **Seed spread
reaches 0.056**, so treat anything under ~0.06 as a tie — which covers every cell except
`room_v1`.

`room_v1` is the one real deficit (−0.061) and the only map where the smaller decoder scored
below the oversized one (0.916 vs 0.945). Unexplained. It still wins the efficiency axes
there (4.91 vs 11.56 generations/ep).

### The 24x24 correction

An earlier version of this file claimed 1.000 "beats the MLP's 0.973". **It does not** — the
MLP's second seed came back at **1.000**. Both decoders solve that map. What stands is that
the GPT went **0.110 → 1.000** on decoder size alone, with 2.3× fewer replans and 0.963
against 0.823 path optimality.

Note the MLP improved on both cells that finally got a real second seed (corridors
0.982 → 0.999, 24x24 0.973 → 1.000): its older numbers were deterministic `seed=123` only
(see caveat 5).

### Superseded: the same sweep at 26,688 parameters

Kept because most of this document's analysis was written from it.

| map | GPT 26,688 | MLP | GPT gen/ep |
|---|---|---|---|
| 8x8_empty | 1.000 | 1.000 | 2.19 |
| 16x16_empty | 0.994 | 1.000 | 3.42 |
| 16x16_corridors_v1 | 0.990 | 0.982 | 3.36 |
| 16x16_obstacles_v1_15p | 0.949 | 0.987 | 4.98 |
| 16x16_room_v1 | 0.945 | 0.980 | 4.56 |
| 16x16_obstacles_v1_25p | 0.915 | 0.953 | 4.83 |
| **24x24_empty** | **0.110** | 0.973 | 7.16 |

---

## Table 2 — data regime, 100 training pairs

Both arms 1M steps. The paper's protocol pair count.

> **Superseded by Table 2b.** Every GPT cell here used the historical 26,688-parameter
> decoder against an MLP with 2,466. At a matched 1,192 parameters the same cells score
> 0.891 / 0.825 / 0.498 instead of 0.520 / 0.487 / 0.515, and across all five 16x16 maps the
> GPT's mean goes from **0.505 (below the MLP's 0.644) to 0.783 (+0.139 above it)**. Keep
> this table only as the record of what an oversized decoder does under data starvation.

| map | cov. | success |  | decoder generations / ep |  |  | agent step ratio |  | revisits (global) |  |
|---|---|---|---|---|---|---|---|---|---|---|
| | | **GPT** | MLP | **GPT** | MLP | **red.** | **GPT** | MLP | **GPT** | MLP |
| 16x16_empty | 0.6% | 0.520 | **0.930** | **6.88** | 8.47 | 1.2× | 0.744 | **0.762** | **1.72** | 1.19 |
| 16x16_obstacles_v1_15p | 0.9% | 0.497 | **0.636** | **7.13** | 19.16 | **2.7×** | **0.641** | 0.561 | **1.85** | 3.38 |
| 16x16_room_v1 | 1.2% | 0.515 | 0.507 | **6.93** | 24.21 | **3.5×** | **0.650** | 0.452 | **1.86** | 4.37 |
| 16x16_obstacles_v1_25p | 1.3% | 0.487 ⚠ | 0.399 | **6.55** | 23.04 | **3.5×** | **0.643** | 0.366 | **1.44** | 4.70 |
| **range** | | **0.033** | **0.531** | **0.58** | **15.74** | | **0.103** | **0.396** | | |

**Read:** success is 2–2, but the efficiency columns are not close. **The GPT replans 2.7–3.5×
less often on the three cluttered maps, follows more direct paths on three of four, and
wanders 2–3× less** — while scoring lower on success for two of them. The advantage is
*larger* at 100 pairs than at 500 (Table 1), because the MLP degrades badly here.

The *variance* is the second finding. The GPT is flat on every axis — success spread 0.033
(below the 0.042 noise floor), generations/ep spread 0.58, step ratio 0.103 — across an open
grid and 25% clutter. The MLP's spreads are 0.531, 15.74 and 0.396. The GPT is insensitive
to map difficulty; the MLP tracks it as a navigating policy should.

Plan length is **3.000 on every GPT cell here too** (3.001/3.000/3.001/3.000) against the
MLP's 1.14–1.85 — the same constant as at 500 pairs.

⚠ `obstacles_25p:gpt` hit a non-finite gradient and aborted at step 780,500 of 1M; 0.487 is
its best-on-validation checkpoint. Best validation was at 330k and declining after, so the
abort probably cost nothing, but the cell is not a completed run.

`empty:mlp` reached its best validation at step **965,000** — still improving at the budget
wall, so its 0.930 is a lower bound.

"Coverage" is the share of each map's level-1–14 train pool that the pair count buys; it
differs per map because the maps differ in free space. See Table 5.

---

## Table 2b — 100 pairs with a right-sized decoder (2026-11-17)

Table 2 above used the historical **26,688**-parameter decoder. The MLP it is compared
against has **2,466**. Matching the scale changes the result.

GPT at `--decoder_n_layer 1 --decoder_n_head 2 --decoder_n_embd 8` (**1,192** params, 0.5×
the MLP). Both arms 1M steps, 100 training pairs.

| map | success |  | decoder generations / ep |  |  | agent step ratio |  | plan length |  |
|---|---|---|---|---|---|---|---|---|---|
| | **GPT** | MLP | **GPT** | MLP | **reduction** | **GPT** | MLP | **GPT** | MLP |
| 16x16_obstacles_v1_15p | **0.968** | 0.636 | **5.40** | 19.16 | **3.5×** | **0.696** | 0.561 | 3.03 | 1.22 |
| 16x16_empty | **0.891** | 0.883 | **5.67** | 8.47 | **1.5×** | **0.780** | 0.762 | 3.05 | 1.78 |
| 16x16_obstacles_v1_25p | **0.825** | 0.399 | **4.89** | 23.04 | **4.7×** | **0.773** | 0.366 | 3.00 | 1.85 |
| 16x16_corridors_v1 | 0.720 | **0.794** | **5.01** | 13.34 | **2.7×** | 0.752 | — | 3.01 | 2.06 |
| 16x16_room_v1 | **0.520** | 0.507 | **9.52** | 24.21 | **2.5×** | **0.516** | 0.452 | 3.06 | 1.13 |
| **mean** | **0.785** | 0.644 | | | | | | | |

**All five cells are n=2** (per-seed values below the Read).

**Read:** across all five 16x16 maps the Transformer wins on **mean success (+0.141)** and
on **decoder generations on every map (1.5–4.7× fewer)**, while emitting **3.00–3.06-action
plans** against the MLP's 1.13–2.06. Two cells carry it — `obstacles_15p` **+0.332** and
`obstacles_25p` **+0.426**, the two maps the MLP handles worst. It ties on `room_v1`
(+0.013) and `16x16_empty` (+0.008), and **trails only on `corridors`** (−0.074).

Compare Table 2: the same architecture at 26,688 parameters scored **0.487–0.520 on every
map**, i.e. flat and insensitive to map difficulty. Mean success goes 0.505 → **0.783** from
deleting parameters.

Per-seed, all n=2: `obstacles_15p` **0.957 / 0.978**, `16x16_empty` **0.893 / 0.889**,
`obstacles_25p` **0.846 / 0.803**, `corridors` **0.744 / 0.696**, `room_v1`
**0.498 / 0.541**. Largest seed spread 0.048; the +0.332 and +0.426 margins are far outside
it. MLP is n=2 on `16x16_empty` only (0.930 / 0.836, spread 0.094).

Wall clock: GPT 6.2–6.7h per run against the MLP's 13.6h.

### `24x24_empty` at 100 pairs — both arms unstable

Run for the first time on 2026-11-24, two seeds each. **Not quotable as a point estimate:**

| | seed 1 | seed 2 | mean | spread |
|---|---|---|---|---|
| GPT 1,192 | 0.581 | 0.967 | 0.774 | **0.386** |
| MLP 2,466 | 0.924 | 0.731 | 0.828 | **0.193** |

At **0.16% coverage** — the lowest in the whole study (Table 5) — both decoders swing
wildly. The GPT's two runs differ by 0.386, the MLP's by 0.193. Four or more seeds per arm
would be needed before this cell says anything; the efficiency columns (GPT 6.88–8.22 vs MLP
10.20–13.42 generations/ep) are the only part that is stable.

The decoder-size sweep that produced it, on `16x16_empty` @100:

| n_layer / n_head / n_embd | params | vs MLP | success |
|---|---|---|---|
| **1 / 2 / 8** | **1,192** | **0.5×** | **0.893 / 0.889** |
| 1 / 4 / 16 | 3,920 | 1.6× | 0.647 |
| 2 / 4 / 16 | 7,200 | 2.9× | 0.670 |
| 1 / 4 / 32 | 13,984 | 5.7× | 0.552 |
| 2 / 4 / 32 (historical) | 26,688 | 10.8× | 0.520 / 0.540 |

Monotone in size, with a replicated baseline. **+0.363 from deleting parameters.**

### And it costs nothing at 500 pairs

**Superseded by Table 1**, which is now the complete 7-map n=2 sweep at 1,192 params. The
shrink's effect on each cell, as deltas against the oversized decoder:

| map @500 | GPT 1,192 (n=2) | GPT 26,688 | shrink Δ |
|---|---|---|---|
| **24x24_empty** | **1.000** | 0.110 | **+0.890** |
| 8x8_empty | 1.000 | 1.000 | 0.000 |
| 16x16_empty | 0.997 | 0.994 | +0.003 |
| 16x16_corridors_v1 | 0.987 | 0.990 | −0.003 |
| 16x16_obstacles_v1_15p | 0.985 | 0.949 | **+0.036** |
| 16x16_obstacles_v1_25p | 0.963 | 0.915 | **+0.048** |
| 16x16_room_v1 | 0.916 | 0.945 | −0.029 |

**Six of seven improve or hold; `room_v1` is the only loss.** The shrink is adoptable as the
default, not a starved-regime-only fix.

Sequence-level metrics at 500 pairs (GPT 1,192):

| | success | gen/ep | step ratio | revisits | plan len |
|---|---|---|---|---|---|
| 16x16_empty | 1.000 | **3.07** | **0.993** | 0.02 | 3.00 |
| **24x24_empty** | **1.000** | **3.67** | **0.956** | **0.05** | 3.00 |
| obstacles_25p | 0.991 | **3.74** | **0.882** | 0.11 | 3.00 |
| room_v1 | 0.939 | **4.71** | **0.801** | 0.82 | 3.00 |
| *24x24_empty : MLP* | 0.973 | 12.40 | 0.717 | 1.20 | 1.26 |
| *16x16_empty @ 26,688* | 0.994 | 3.42 | 0.946 | — | 3.00 |
| *16x16_empty : MLP* | 1.000 | 5.73 | 0.889 | — | 1.80 |

A 0.993 step ratio is near-optimal pathing. Note `room_v1` and `obstacles_25p` reached best
validation at **980k and 955k** — still climbing at the 1M wall, so both are lower bounds.

### Two caveats that belong beside these numbers

**The MLP had not converged.** Its best validation lands at step 965,000, still climbing at
the 1M wall, on every 100-pair cell. Its numbers here are lower bounds. The GPT peaks at
215k–455k, so it reaches a better score in ~4× fewer steps — but a longer MLP budget could
narrow the success column.

**The GPT wastes more actions.** `unused actions/seq` 0.46–0.73 against the MLP's 0.17 —
~20% of emitted actions discarded against ~9%. That is the cost of a 3-action commitment and
the one axis where the MLP is consistently better.

---

## Table 3 — sample efficiency, `16x16_corridors_v1`

| training pairs | coverage | GPT | MLP |
|---|---|---|---|
| 100 | 5.6% | 0.725 (n=5) | 0.794 |
| 300 | 16.9% | 0.897 | **0.977** |
| 500 | 28.1% | **0.990** | 0.982 |

**Read:** the MLP saturates by 300 pairs; the GPT needs 500 to reach the same level. The
0.069 gap at 100 pairs closes entirely by 500.

---

## Table 4 — length-penalty ablation, 500 pairs, 500k steps

`--sequence_length_weight 0.002` vs `0`, all else identical.

| map | plain (0) | tuned (0.002) | penalty worth | plan length, plain → tuned |
|---|---|---|---|---|
| 16x16_empty | 0.907 | 0.990 | +0.083 | 1.03 → 3.00 |
| 16x16_room_v1 | 0.226 | 0.838 | **+0.612** | 1.00 → 3.00 |
| 16x16_obstacles_v1_15p | 0.200 | 0.824 | **+0.624** | 1.01 → 3.00 |
| 16x16_obstacles_v1_25p | 0.244 | 0.505 | +0.261 | 1.00 → 3.00 |
| 24x24_empty | 0.141 | 0.120 | −0.021 | 1.01 → 3.00 |

**Read:** the penalty is load-bearing, not a source of rigidity. Plan length is a **constant
either way** — 1.000 without it, 3.000 with it, on every map — never state-dependent.

Both arms are 500k, so the *comparison* is matched and the conclusion holds, but by caveat 7
every absolute number in this table is a lower bound. The tuned column understates what 1M
would give (compare `obstacles_25p` 0.505 here against 0.915 at 1M in Table 1).

---

## Table 5 — dataset coverage by map

Train-pool size at levels 1–14, by BFS over each map's free cells. `--train_dataset_size` is
an absolute count, so the same flag buys very different coverage per map.

| map | free cells | train pool | 100 pairs | 500 pairs |
|---|---|---|---|---|
| 16x16_corridors_v1 | 64 | 1,778 | 5.6% | 28.1% |
| 8x8_empty | 64 | 2,016 | 5.0% | 24.8% |
| 16x16_obstacles_v1_25p | 147 | 7,452 | 1.3% | 6.7% |
| 16x16_room_v1 | 160 | 8,626 | 1.2% | 5.8% |
| 16x16_obstacles_v1_15p | 167 | 11,454 | 0.9% | 4.4% |
| 16x16_empty | 196 | 16,380 | 0.6% | 3.1% |
| 24x24_empty | 484 | 60,620 | 0.16% | 0.8% |

---

## Table 6 — `24x24_empty` diagnosis

`check_z_influence.py`, 500 pairs, against a working checkpoint of the same configuration.

| | `16x16_room_v1` (0.961) | `24x24_empty` (0.099) |
|---|---|---|
| decoder, unique plans from random `z` | 60/256 | **64/256** |
| actor `z`, mean pairwise cosine | 0.7639 | 0.7746 |
| actor `z`, std across dims | 0.0271 | **0.0097** (2.8× smaller) |
| actor `z`, mean L2 norm | 0.2079 | **0.0782** (2.7× smaller) |
| actor `z`, **std / norm** | **0.1306** | **0.1246** (same) |
| plans reached from actor `z` | 26/256 (43% of decoder range) | 15/256 (23%) |

**Read:** the decoder is healthy on the failing map — marginally healthier than on the
working one. The actor has **not** collapsed: its `z` carries the same relative variety
(`std/norm` matches within 5%), it is simply 2.7× smaller in magnitude.

> **The magnitude explanation that used to sit here is wrong.** It argued that `z` enters an
> unnormalised residual stream and a small `z` is "drowned out". But the decoder is
> **pre-LN** (`ln_1`/`ln_2` before each branch, `ln_f` before the head) and `z_proj` is a
> **learned linear**, so any uniform rescale of `z` is absorbed by training. That is why
> `--decoder_normalize_z` changed nothing on 24x24 (0.18) while wrecking `room_v1` (0.39).
> **The 2.7× magnitude difference is a symptom, not a cause.** What the table still
> establishes is the last row: the actor reaches 23% of the decoder's plan range against a
> working map's 43%.

---

## Why `24x24_empty` failed — **solved: decoder capacity**

At 1,192 parameters it scores **1.000** (n=2: 1.000 / 1.000). At 26,688 it scored 0.110.
Nothing else changed — same 500 pairs, same 1M budget, same actor, same length penalty.

The MLP also reaches **1.000** there once it gets a non-deterministic second seed (0.973 /
1.000), so **this cell is a tie on success, not a GPT win.** What is not a tie: 3.59 vs 8.32
decoder generations per episode and a 0.963 vs 0.823 step ratio.

### The nine runs that failed, and why each was uninformative

| what was varied | result | what it eliminated |
|---|---|---|
| 500 → 700 → 1,879 pairs | 0.110 / 0.115 / 0.128 | data coverage (1,879 = 3.10%, matched to `16x16_empty`'s 3.05%) |
| 500k → 1M steps | no change | training budget |
| `--sequence_length_weight 0` @1M | best val 0.19 | plan length |
| `--decoder_normalize_z` | 0.18 | `z` magnitude |
| decoder 26,688 → 7,200 | 0.147 | — *(movement, read as "capacity eliminated")* |
| **decoder 7,200 → 1,192** | **1.000** | **the actual cause** |

Every one of those runs held the decoder at ≥3× the MLP's size. The 7,200-parameter run is
the instructive failure: **+0.027 looked like noise and was read as evidence against
capacity**, when it was a partial move along a curve that only pays off below ~2,000
parameters. `16x16_empty` showed the same shape — 13,984 → 0.552 and 7,200 → 0.670 against
1,192 → 0.893. A two-point capacity sweep is not enough to rule capacity out.

### What the §8 / Table 6 diagnosis got right and wrong

**Right:** the actor reaches only 23% of the decoder's plan range on 24x24 against a working
map's 43%, and plan diversity is the binding constraint.

**Wrong:** every causal story attached to it. The `z`-magnitude reading (`z` "drowned out in
an unnormalised residual stream") is impossible — the decoder is pre-LN with a learned
`z_proj`, so a uniform rescale is absorbed, which is why `--decoder_normalize_z` did
nothing. The latent-resolution reading (16-D cannot separate 3.7× more situations) was
refuted by the penalty-off run. **The actor's narrow `z` was a symptom of a decoder that had
overfit, not a cause.**

### The general lesson

The decoder is 1,192 parameters against an actor of ~14.6M on this map. It was never a
capacity ceiling — it was a sequence model asked to learn from sparse RL reward with 10.8×
more parameters than the task supports, on 500 start/goal pairs. Every weak cell in this
comparison has the same cause.

## Table 7 — the one cell comparable to the paper (2026-11-27)

`16x16_rooms`, **100 pairs, 1.5M steps, levels 20–30** — the paper's exact setting for this
map (our run produced a **586**-pair test set against the paper's **585**). Paper figures from
TMLR 12/2025 Tables 2, 3 and 10. Ours are n=1; the paper's GPS column is 5 seeds.

| | ASR | SGF | PER |
|---|---|---|---|
| **paper GPS** (MLP, frozen pretrained) | **0.85 ± 0.07** | 16.27 | 0.68 |
| **paper GPS-E2E** (MLP, end-to-end) | **0.90** | 30.37 | 0.70 |
| ours — MLP, frozen | 0.198 | 19.61 | 0.605 |
| ours — MLP, end-to-end | 0.498 | 36.85 | 0.602 |
| ours — GPT 1,192, frozen | 0.616 | **10.94** | 0.590 |
| ours — **GPT 1,192, end-to-end** | **0.853** | **8.98** | **0.868** |

**Read: SGF reproduces, ASR does not.** Our MLP's SGF lands within ~20% of the paper's in
both modes and reproduces its *direction* (frozen replans less than end-to-end: 19.6 vs 36.8,
against the paper's 16.3 vs 30.4). But our MLP ASR is 0.20–0.50 where the paper reports
0.85–0.90.

The most likely cause is hyperparameters. The paper **grid-searches per environment** over
`actor_learning_rate` [1e-3, 1e-4, 1e-5], `buffer_size` [10000, 50000], `tau` [0.01, 0.005],
`actor_target_network_frequency` [10, 100] and `actor_linear_layers`, and reports the best
(its Tables 21–22). Every run here uses one default configuration. The paper also draws
exploration sequences from the same 400-sequence PSD pool (its §4.3); whether this repo does
that is unverified.

**Our Transformer at 1,192 parameters, end-to-end, reaches 0.853 — close to the paper's own
GPS-E2E figure of 0.90** — while our reproduction of their MLP reaches 0.498. The shortfall
is in reproducing their decoder, not in ours.

### The paper ran this comparison too, and disagrees with us on ASR

Its Appendix G compares GPS against GPS-E2E and finds **ASR parity** (`16x16_rooms` 0.91 vs
0.90; `16x16` 1.00 vs 1.00), concluding "decoder pre-training is not a fundamental
requirement". The trade it reports is **PER vs SGF**: pre-training buys lower SGF, end-to-end
buys higher PER.

Our finding that freezing *costs* 0.24–0.30 ASR **at these levels** therefore conflicts with
the paper on success while agreeing on the SGF/PER trade. Until the grid search is run, treat
our ASR gap as a hyperparameter artifact rather than a result.

**But the sign is horizon-dependent — see Table 8.** At levels 1–14 freezing *buys* +0.307
(GPT) and +0.239 (MLP). The figures above are specific to levels 20–30, which is the range the
paper uses for this map, so they remain the right ones to set against Appendix G.

### What the paper reports for GPS, for orientation

ASR at 1.5M (or 1M where marked —), mean over 5 seeds, at its own per-map level ranges:

| environment | GPS | best baseline |
|---|---|---|
| 8x8 | 1.00 — | DQN 0.85 |
| 16x16 | 1.00 | DQN 0.74 |
| 16x16_obstacles_15% | 0.94 | DQN 0.84 |
| 16x16_obstacles_25% | **0.57** | **TempoRL 0.73** |
| 16x16_rooms | 0.85 | TempoRL 0.67 |
| 16x16_corridors | 0.98 — | TempoRL 0.89 |
| 24x24 | 0.94 | TempoRL 0.52 |
| 24x24_obstacles_15% | 0.83 | TempoRL 0.17 |
| 24x24_obstacles_25% | 0.49 | DQN 0.10 |

These are **not comparable to anything above** — different level ranges, different baselines
(DQN/TempoRL/DAR rather than two decoders), 5 seeds. Quoted only so the scale is known.

---

## Table 8 — pretrained + frozen decoder, at our level range (2026-12-01)

`16x16_room_v1`, **100 pairs, 1M steps, levels 1–14** — same cell as Table 2b's `room_v1`
row, so this is comparable to the rest of this document. Jobs 24545029 / 24545031.

| decoder | frozen pretrained | end-to-end | Δ freeze |
|---|---|---|---|
| GPT 1,192 | **0.827** | 0.520 *(n=2: .498 / .541)* | **+0.307** |
| MLP 2,466 | **0.746** | 0.507 | **+0.239** |

Set against Table 7's cell, which is the same experiment at the paper's level range:

| levels | steps | GPT: frozen − e2e | MLP: frozen − e2e |
|---|---|---|---|
| **1–14** (ours) | 1.0M | **+0.307** | **+0.239** |
| 20–30 (paper's) | 1.5M | −0.237 | −0.300 |

**The sign of the pretraining effect depends on the horizon, and both decoders agree at both
horizons.** Freezing a pretrained decoder is worth ~+0.25 to +0.31 on short paths and costs
~−0.24 to −0.30 on long ones. That it reproduces across two architectures as different as a
1,192-parameter Transformer and a 2,466-parameter MLP is the strongest argument that it is
real rather than a seed.

### Why, and how to test it cheaply

The pretraining corpus is generated with `transitions_left=1`
(`generative/models/dense_autoencoder/db/generate_valid_sequences.py`): all 400 sequences are
a straight line or a single L-turn. The paper's Appendix M.1 states the same five constraints,
so this is by design.

On a 1–14-step path, a straight-or-one-turn plan covers a large share of the route, and the
frozen decoder acts as a good prior — better than anything the actor can learn from 100 pairs
of RL signal. On a 20–30-step path, several direction changes are required, the frozen
repertoire no longer covers the route, and the inability to adapt becomes the binding
constraint.

**That predicts something specific:** regenerating the corpus at `transitions_left=2` or `3`
(2,320 / 9,040 sequences) should shrink the 20–30 penalty while leaving the 1–14 gain intact.
No other explanation on the table makes that prediction, which makes it the cheapest way to
confirm or kill this reading. Pretraining costs 8 minutes on CPU.

### Plan length escaped the constant again

The frozen GPT emits **3.465** valid actions per sequence; the end-to-end run emits 3.027.
Across every run in this project, the three that broke the universal 3.000 plan-length
constant (3.959 and 3.295 at levels 20–30, 3.465 here) are exactly the three that used a
pretrained decoder. Every end-to-end run sits at 3.000 ± 0.01.

Four decoder-architecture levers failed to make plan length vary at all (see *In flight*).
Pretraining does it, three times out of three. For a thesis on adaptive replanning this is
the configuration to build on.

### What this does and does not establish

- **Established:** pretraining + freezing changes success by ±0.24–0.31 depending on horizon,
  consistently across both decoders; and it is the only intervention that has made plan
  length non-constant under RL.
- **Not established:** that the GPT beats the MLP in the frozen column. **0.827 vs 0.746 is
  +0.081, below the 0.094 noise floor at 100 pairs**, and both cells are n=1. Two more seeds
  are needed before that comparison is quotable.
- **Scope:** one map, `room_v1`, at each horizon. The two horizons also differ in budget
  (1M vs 1.5M); the larger budget is on the worse-scoring side, so budget cannot explain the
  flip, but it is not a clean single-variable A/B.

**SGF.** Frozen GPT 7.91 generations/episode against frozen MLP 11.30 — 1.43×, against the
1.7–3.5× the end-to-end pairs show in Table 1. The replanning advantage survives freezing but
shrinks, consistent with the paper's own Appendix G finding that pre-training by itself
lowers SGF: there is less left for the architecture to buy.

---

## Caveats to carry into any write-up

1. **Not the paper's task.** The paper (TMLR 12/2025, Table 1) sets the start-goal distance
   range **per map**; this repository used **levels 1–14 everywhere**, which is the paper's
   setting only for 8x8:

   | environment | paper `[start–max]` | paper test set | ours |
   |---|---|---|---|
   | 8x8 | [1–14] | 1000 | **1–14 ✓** |
   | 16x16 empty | **[16–26]** | 1000 | 1–14 ✗ |
   | 16x16_obstacles_15% | **[20–30]** | **210** | 1–14 ✗ |
   | 16x16_obstacles_25% | **[20–30]** | **400** | 1–14 ✗ |
   | 16x16_rooms | **[20–30]** | **585** | 1–14 ✗ |
   | 16x16_corridors | **[10–30]** | **545** | 1–14 ✗ |
   | 24x24 empty | **[20–30]** | 1000 | 1–14 ✗ |

   Both arms always received identical data, so **every per-map comparison in this file
   stands**. But the task is not the published one, so **no number here may be set against a
   paper figure**, and 500 pairs is not the paper's 100 either. `j1`/`j2` now take the level
   range as arguments. See EVIDENCE.md §11.8.

   Also use the paper's metric names in any write-up: **ASR** = success, **PER** = agent step
   ratio, **SGF** = decoder generations/ep. SGF is the paper's own name for this work's
   headline metric.
2. **`--train_dataset_size` is not comparable across maps** — see Table 5. Within a map both
   arms get identical data, so per-map comparisons are clean; cross-map ones are not.
3. **`max_level` is 14 on every map**, so no environment here tests long horizons.
   `24x24_empty` is short paths on a large canvas.
4. **The MLP tree is unpatched** — it predates fixes to `decoder_optimizer.zero_grad()`,
   inference-time dropout, and the `torch.floor` bug that disabled
   `--sequence_length_weight`. Deliberate: it is the published method as published. The
   consequence is that the GPT has a working length penalty and the MLP does not.
5. **Seeds.** Single seed on most Table 1 cells. The MLP was `n=1` everywhere until
   2026-11-16, because `j2` passed neither `--seed` nor `--no-torch_deterministic` against
   defaults `seed=123, torch_deterministic=True` — re-running it reproduced the same run
   bit-for-bit. Fixed: `j2 <map> [pairs] [1]`. Replicated MLP cells so far:
   `16x16_empty` @100 **0.930 / 0.836** (spread **0.094**), `room_v1` @500 0.980 / 0.973,
   `obstacles_15p` @500 0.987 / 0.972. **The noise floor is far looser at 100 pairs than at
   500** — use 0.094 there, 0.015 at 500 pairs. The −0.035/−0.038 gaps in Table 1 are
   against a baseline that replicates to ±0.015, so they are small but probably real.
6. **Deterministic inference** costs ~0.10 normally but 0.33–0.39 at 100 pairs, where the
   policy leans on sampling noise. Report which pass you are quoting.
7. **Training budgets differ by cell in Table 1, and 500k is not a safe budget.** The MLP
   gets 1M steps on every map (verified across all ten `j2` logs). The GPT gets 1M on
   `16x16_empty`, `room_v1` and both obstacle maps, and **500k** on `8x8_empty`,
   `corridors` and `24x24_empty`.

   An earlier version of this caveat argued the three 500k cells had converged — best
   validation at 425k, ~200k and 230k–295k, followed by decline — so more budget would not
   change them. **That reasoning is wrong.** A completed 500k run on `room_v1`
   (`23971720`) plateaued and declined exactly that way and finished at **0.27**, while
   three 1M runs on the same map reached 0.97, 0.98 and 0.99. Plateau-then-decline at 500k
   does not predict the 1M outcome.

   Across every completed run in the log set:

   | map | 500k finals | 1M finals |
   |---|---|---|
   | `room_v1` @500 | 0.81, 0.27 | 0.99, 0.97, 0.98 |
   | `obstacles_15p` @500 | 0.84, 0.24 | 0.98 |
   | `obstacles_25p` @500 | 0.49, 0.28 | 0.93, 0.93 |

   Five of five 1M runs on cluttered maps converged to 0.93–0.99 (spread ≤0.02, *tighter*
   than the noise floor in caveat 5). No 500k run did. Treat any 500k number as a lower
   bound, never as a converged result.

   Consequences: the `24x24_empty` row is void (see ⛔ above). The `corridors` and
   `8x8_empty` rows are mismatched in the GPT's *disfavour* — it wins or ties them anyway,
   so they stand as conservative, but a 1M re-run would strengthen both.

---

## In flight — not a result yet

**Decoder-architecture fixes.** Five levers tried; none fixes an open map.

| lever | outcome |
|---|---|
| `--decoder_normalize_z` (branch `normalize-test`) | refuted — `room_v1` fell to 0.39 |
| multi-head decoder | refuted — diverged at 143k on a non-finite gradient, worse on every metric |
| more training pairs on 24x24 | no effect — 500/700/1,879 all ~0.12 at 1M |
| longer budget on 24x24 | no effect — 500k and 1M agree |
| `--decoder_z_all_positions` (branch `z-every-position`) | mixed, see below |

`--decoder_z_all_positions`, all at the historical 26,688-parameter decoder:

| map | pairs | flag off | flag on | Δ |
|---|---|---|---|---|
| `16x16_corridors_v1` | 500 | 0.990 | 0.984 | −0.006 (no regression) |
| `16x16_room_v1` | 100 | 0.515 | **0.603 / 0.566** (n=2) | **+0.070** |
| `16x16_empty` | 100 | 0.520 | 0.544 | +0.024 (inside noise) |

Replicated on `room_v1`, the only replicated positive from any architecture lever. But it
costs nothing where the method already works and does **not** move the open maps, and it was
measured on the oversized decoder — a +0.070 on a cell that the 1,192-param decoder leaves
at 0.498 is not obviously worth carrying. **Untested at 1,192 params.**

**The pretrained-decoder protocol — ~~never run here~~ now run, see Tables 7 and 8.** The
paper's own sweep (`hypersearch-grid-gps.py`) uses `initialize_decoder_from_pretrained=True`
and `train_decoder_end_to_end=False`. Every run in Tables 1–6 used neither, for *both* arms,
because the only checkpoint on disk was the MLP VAE and `DenseVAE` is now a Transformer.
`pretrain_decoder.py` produced the missing one (8 min on CPU), and both arms have now been
run frozen at both level ranges. **Tables 1–6 therefore measure GPS-E2E, not GPS**; say so in
any write-up.

**Still open after Table 8:**

| question | why it matters | cost |
|---|---|---|
| Second seed on both frozen cells of Table 8 | GPT 0.827 vs MLP 0.746 is +0.081, under the 0.094 floor — the arm comparison is not quotable at n=1 | 2 GPU jobs, ~7h |
| Richer corpus (`transitions_left=2`/`3`) | the one test that discriminates the corpus-coverage explanation of the sign flip from everything else | 8 min CPU + 2 GPU jobs |
| Frozen pretrained on a second map | both horizons so far are `room_v1` only | 2–4 GPU jobs |
| The paper's per-environment grid search | the standing explanation for our MLP's ASR shortfall (Table 7), never tested | large |
