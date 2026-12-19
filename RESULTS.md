# Results — Transformer decoder vs MLP decoder in GPS

Final baseline comparison. Numbers only; reasoning and diagnosis are in
[`EVIDENCE.md`](EVIDENCE.md) §8 and **§11 (current state — read first)**, full history in
[`TRANSFORMER_INTEGRATION.md`](generative/models/dense_autoencoder/TRANSFORMER_INTEGRATION.md) §10.

Task: from-scratch end-to-end RL, `--train_decoder_end_to_end
--no-initialize_decoder_from_pretrained`. Test set 1,000 start/goal pairs per map.
GPT = minGPT causal decoder (this work). MLP = the paper's decoder, run unmodified from the
`6f627a2` code drop.

> ## ✅ THE LEARNING-RATE SCARE, RESOLVED (2026-12-19)
>
> **Every run in this file, both arms, used `actor_learning_rate` 1e-4.** The paper
> grid-searches it over [1e-3, 1e-4, 1e-5] per environment and reports the best. On the one
> paper-comparable cell (Table 7: `room_v1` @100, levels 20–30, 1.5M, frozen MLP), 1e-4
> scores **0.198** and 1e-3 scores **0.836** — and 1e-3 reproduces the paper's ASR, SGF *and*
> PER simultaneously. **The learning rate is worth 0.64 on that cell.**
>
> That put **Table 2b** at risk: its headline "GPT wins outright at 100 pairs" (0.785 vs
> 0.644) is driven by `obstacles_25p` and `obstacles_15p` — the two cells where a mis-tuned
> MLP would look exactly like a GPT advantage. **Both arms have now been re-run at 1e-3 on
> both maps** (jobs 25665098–101, 100 pairs, levels 1–14, 1M, end-to-end):
>
> | map | MLP 1e-4 → 1e-3 | GPT 1e-4 → 1e-3 |
> |---|---|---|
> | `obstacles_15p` | 0.636 → **0.327** | 0.957/0.978 → **0.979** |
> | `obstacles_25p` | 0.399/0.468 → **0.277** | 0.846/0.803 → **0.864** |
>
> **The MLP gets worse, not better. The margin widens. Table 2b is safe.**
>
> **Status of each claim:**
> - Table 7 (paper reproduction) — **resolved, reproduces at 1e-3.**
> - **Table 2b (100 pairs, GPT wins) — SAFE**, now measured at both learning rates.
> - Table 1 (500 pairs, tie) — probably safe; both arms sit near ceiling. Unverified at 1e-3.
> - Table 8 (frozen decoder band) — unverified at 1e-3, and the one still worth testing:
>   frozen is the regime where 1e-3 helped.
>
> ⚠ **Do not generalize 1e-3.** It wins in the frozen / levels-20–30 / 1.5M regime and loses
> in the end-to-end / levels-1–14 / 1M regime. Choose it per regime and say which you
> measured. `j1` and `j2` both take an `actor_lr` argument (last positional).
> EVIDENCE.md §11.10.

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
> **Third claim (Table 8, updated 2026-12-15):** a pretrained + frozen decoder — the paper's
> actual protocol — **compresses success into a narrow band**, lifting weak configurations and
> capping strong ones. At levels 1–14 every frozen cell lands in 0.648–0.827 where the
> end-to-end cells span 0.399–0.825; at levels 20–30 the band sits lower and costs both arms.
> Everything in Tables 1–6 runs end-to-end, i.e. **GPS-E2E, not GPS**. Pretraining is also the
> only intervention that has ever made GPT plan length vary under RL (4 runs for 4).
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
| 16x16_corridors_v1 | 0.720 | **0.795** | **5.01** | 15.05 | **3.0×** | 0.752 | 0.549 | 3.01 | 1.97 |
| 16x16_room_v1 | **0.520** | 0.507 | **9.52** | 24.21 | **2.5×** | **0.516** | 0.452 | 3.06 | 1.13 |
| **mean** | **0.785** | 0.644 | | | | | | | |

**All five cells are n=2** (per-seed values below the Read).

**Read:** across all five 16x16 maps the Transformer wins on **mean success (+0.141)** and
on **decoder generations on every map (1.5–4.7× fewer)**, while emitting **3.00–3.06-action
plans** against the MLP's 1.13–2.06. Two cells carry it — `obstacles_15p` **+0.332** and
`obstacles_25p` **+0.426**, the two maps the MLP handles worst. It ties on `room_v1`
(+0.013) and `16x16_empty` (+0.008), and **trails only on `corridors`** (−0.075).

> The `corridors` MLP cell had no surviving log; the 0.794 quoted here until 2026-12-19 came
> from a run whose output is not in `sbatch/logs/` under any sbatch family. Re-run as job
> **25584292**: **0.795**, reproducing the lost number to 0.001. The row now carries that
> run's SGF (15.05) and PER (0.549), which the original never recorded.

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

### RESOLVED (2026-12-19): it was the actor learning rate

The MLP rows above used `actor_learning_rate` **1e-4**. The paper grid-searches it over
**[1e-3, 1e-4, 1e-5]** per environment and reports the best. Re-running the frozen MLP cell
at the other two values:

| frozen MLP, this cell | ASR | SGF | PER | job |
|---|---|---|---|---|
| **paper GPS** | **0.85 ± 0.07** | **16.27** | **0.68** | 5 seeds |
| **ours, `actor_lr` 1e-3** | **0.836** | **15.41** | **0.674** | 25584076 |
| ours, 1e-4 *(the default, and every other run in this file)* | 0.198 / 0.195 | 19.61 | 0.605 | 24465045 / 25018624 |
| ours, 1e-5 | 0.191 | 16.82 | 0.646 | 25584077 |

**At 1e-3 all three metrics land on the paper's numbers at once.** ASR is inside its error
bar, SGF within 5%, PER within 1%. A seed does not do that — the 1e-4 cell itself replicates
at 0.198/0.195, so the 0.64 spread is the learning rate and nothing else.

**The reproduction succeeds.** The earlier reading — "SGF reproduces, ASR does not, probably
hyperparameters" — was right about the cause and is now measured rather than conjectured.

✅ **And it does not threaten Table 2b — measured, not assumed.** Every number in Tables 1–6
and 8, both arms, used 1e-4, and this cell shows 1e-4 costing the MLP 0.64 here. Both arms
have since been re-run at 1e-3 on the two cells Table 2b's margin rests on: the MLP got
**worse** (0.636 → 0.327 on `obstacles_15p`, 0.399/0.468 → 0.277 on `obstacles_25p`) and the
GPT did not move. The 0.64 effect is confined to this regime — frozen decoder, levels 20–30,
1.5M — and reverses at levels 1–14. EVIDENCE.md §11.10.

The paper also draws exploration sequences from the same 400-sequence PSD pool (its §4.3);
**this repo does too** — `gps_simplegrid_levels.py:1656` builds the pool from
`generate_valid_sequences()`, whose output is set-identical to the pretraining corpus. That
is not a source of difference.

**Our Transformer at 1,192 parameters, end-to-end, reaches 0.853 — close to the paper's own
GPS-E2E figure of 0.90** — while our reproduction of their MLP reaches 0.498. The shortfall
is in reproducing their decoder, not in ours.

### The paper ran this comparison too, and disagrees with us on ASR

Its Appendix G compares GPS against GPS-E2E and finds **ASR parity** (`16x16_rooms` 0.91 vs
0.90; `16x16` 1.00 vs 1.00), concluding "decoder pre-training is not a fundamental
requirement". The trade it reports is **PER vs SGF**: pre-training buys lower SGF, end-to-end
buys higher PER.

Our frozen-vs-e2e figures at 1e-4 showed freezing *costing* 0.24–0.30 ASR, conflicting with
that parity claim. **That conflict is now explained**: at 1e-4 the frozen MLP is crippled
(0.198), and at the paper's own best learning rate it reaches 0.836 — parity with the 0.90
e2e figure, within the spread the paper itself reports. The SGF/PER trade reproduces either
way.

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

## Table 8 — pretrained + frozen decoder, at our level range (updated 2026-12-15)

The paper's own protocol — pretrain the decoder offline, freeze it during RL — run at **our**
level range so it is comparable to the rest of this document. Everything else here is
end-to-end, i.e. **GPS-E2E, not GPS**.

`16x16_room_v1`, **100 pairs, 1M steps, levels 1–14** (same cell as Table 2b's `room_v1` row).
Jobs 24545029 / 24545031 / 24659562 / 24659563.

| decoder | frozen pretrained | end-to-end | Δ freeze |
|---|---|---|---|
| GPT 1,192 | **0.810** *(n=2: .827 / .792)* | 0.520 *(n=2: .498 / .541)* | **+0.290** |
| MLP 2,466 | **0.771** *(n=2: .746 / .796)* | 0.507 | **+0.264** |

`16x16_obstacles_v1_25p`, same configuration. Jobs 24659564 / 24659565, n=1.

| decoder | frozen pretrained | end-to-end | Δ freeze |
|---|---|---|---|
| GPT 1,192 | 0.715 | **0.825** | **−0.110** |
| MLP 2,466 | **0.648** | 0.399 | **+0.249** |

And Table 7's cell, the same experiment at the paper's level range (1.5M, levels 20–30, n=1):

| | frozen | e2e | Δ freeze |
|---|---|---|---|
| GPT 1,192 | 0.616 | 0.853 | −0.237 |
| MLP 2,466 | 0.198 | 0.498 | −0.300 |

### What the six cells actually say

**Not** "freezing helps at short horizons and hurts at long ones for both decoders" — that
was the `room_v1`-only reading and `obstacles_25p` breaks it, where freezing *costs* the GPT
0.110 while *buying* the MLP 0.249.

What fits all of it: **the frozen decoder compresses outcomes into a band.** Every frozen
cell at levels 1–14 lands in **0.648–0.827** regardless of decoder or map, while the matching
end-to-end cells span **0.399–0.825**. Freezing lifts whatever sat below the band and pulls
down whatever sat above it:

| cell | e2e | frozen | |
|---|---|---|---|
| MLP, `obstacles_25p` | 0.399 | 0.648 | lifted |
| GPT, `room_v1` | 0.520 | 0.810 | lifted |
| MLP, `room_v1` | 0.507 | 0.771 | lifted |
| GPT, `obstacles_25p` | **0.825** | 0.715 | **pulled down** |

At levels 20–30 the band sits lower — 0.198 to 0.616 — and so costs both arms. The band's
*height* is what depends on horizon, not the sign of the effect.

### Why the band, and how to test it

The pretraining corpus is generated with `transitions_left=1`
(`generative/models/dense_autoencoder/db/generate_valid_sequences.py`): all 400 sequences are
a straight line or a single L-turn. The paper's Appendix M.1 states the same five constraints,
so this is deliberate, not an oversight.

A frozen decoder can only emit what that corpus taught it, so it imposes both a floor (a
competent prior, better than 100 pairs of RL signal can buy from scratch) and a ceiling (no
adaptation to the specific map). The band's height should then track how much of a typical
optimal path a straight-or-one-turn plan covers — high at 1–14 steps, low at 20–30.

**Testable:** regenerating the corpus at `transitions_left=2` (400 → 2,320 sequences) should
raise the ceiling — most visibly at levels 20–30, and on `obstacles_25p` where the ceiling
currently costs the GPT 0.110. Pretraining is 8 minutes on CPU; the RL runs are the cost.

### Plan length escaped the constant, four times out of four

Every GPT run with a pretrained decoder has broken the universal 3.000 plan-length constant:
**3.465** and **3.455** (`room_v1`, two seeds), **3.353** (`obstacles_25p`), and the
levels-20–30 figures in §11.3 of EVIDENCE.md. Every from-scratch GPT run in this project sits
at **3.000 ± 0.01** — including the matching end-to-end `room_v1` run at 3.027.

Four decoder-architecture levers failed to make plan length vary at all (see *In flight*).
Pretraining does it every time. **For a thesis on adaptive replanning, this is the
configuration to build on** — it is the only one where the quantity you want to make
state-dependent is not pinned to a constant before you start.

### What this does and does not establish

- **Established:** a pretrained+frozen decoder moves success by −0.11 to +0.29 at levels 1–14
  and −0.24 to −0.30 at levels 20–30, with the direction set by where the end-to-end baseline
  sat relative to the band. Replicated n=2 on `room_v1`.
- **Established:** pretraining is the only intervention that has made GPT plan length
  non-constant under RL, 4/4.
- **NOT established — withdrawn:** that the GPT beats the MLP in the frozen column. With the
  second seed in, `room_v1` is **0.810 vs 0.771 = +0.039**, and within-arm seed spread (0.035
  and 0.050) is as large as the gap. `obstacles_25p` shows +0.067 at n=1. Both are under the
  0.094 noise floor at 100 pairs. **Treat the frozen column as a tie.**
- **Scope:** two maps at levels 1–14, one at levels 20–30, which also differs in budget
  (1M vs 1.5M). The larger budget is on the worse-scoring side, so budget cannot explain the
  band being lower there, but it is not a clean single-variable A/B.

**SGF survives freezing.** GPT against MLP generations per episode: 7.34 vs 10.36 and
7.91 vs 11.30 (`room_v1`, two seeds), 7.83 vs 11.96 (`obstacles_25p`) — **1.41× to 1.53×**,
against 1.7–3.5× for the end-to-end pairs in Table 1. The replanning advantage is still there
when both decoders are frozen, but smaller, consistent with the paper's Appendix G finding
that pre-training by itself lowers SGF: less headroom left for the architecture to buy.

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
