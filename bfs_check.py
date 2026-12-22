"""BFS check (Phase 1, T7): does embedding distance count grid steps?

Two questions, on a trained checkpoint (+ its T6 target head):

1. **Does the embedding count steps?** For a set of val pairs (one per goal), keep start
   and goal fixed and place the agent on every free cell -- all real states of that
   episode (the observation marks the start cell too, so it must stay put) -- embed each with
   ``Actor.embed`` (T5), and compare ||phi(s_i) - phi(s_j)|| with the BFS steps between the
   two cells (T4). Reports Spearman correlation for pairs <= 5 steps apart (the range the
   monitor works in -- this one decides) and for all pairs, how many steps the median
   distance keeps growing before it goes flat, and the median L2 at exactly 1 and 2 steps:
   the candidate margins m.
2. **Is the target accurate?** On held-out (val-pair) rollouts, ||g_hat - phi(s_end)||,
   median, and as a multiple of m1 (the 1-step distance). Not the all-pairs per-step
   median: once the distance goes flat, long pairs drag that ratio down and inflate any
   error expressed in it (the smoke run read 0.28 as "8.5 steps" when it is ~1.7 x m1).

Writes <out_dir>/pairs.csv, <out_dir>/steps_vs_l2.png and <out_dir>/summary.txt.

    python bfs_check.py --run_dir runs/<run> --obstacle_map 16x16_room_v1 <same flags as fit_target_head.py>

Decision rule (PHASE1_TASKS.md T7), applied to the <= 5-step Spearman: >= ~0.7 -> margin
m = the 1-2 step median, proceed to T8; clearly lower -> the distance does not count steps,
open the temporal-distance task (doc 4.3) before T9.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

from fit_target_head import FitConfig, collect, load_models, make_grid_env, pair_options, to_obs
from generative.replanning.grid_bfs import all_pairs_steps
from generative.replanning.target_head import load_target_head, plan_hidden
from gym_simplegrid.envs.simple_grid_levels import SimpleGridEnv


@dataclass
class BfsCheckConfig(FitConfig):
    n_goals: int = 10
    """goals to place the agent around (taken from the val pairs)"""
    local_max_steps: int = 5
    """'local' Spearman uses pairs at most this many steps apart"""
    target_head_path: str = ""
    """default <run_dir>/target_head.pt; skip part 2 if missing"""
    out_dir: str = ""
    """default <run_dir>/bfs_check"""
    sweep: bool = False
    """also score every actor layer x {euclid, cosine} on the same cell pairs (T7 follow-up,
       options 1+2). Off by default: parts 1 and 2 are unchanged either way."""


def ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), as Spearman needs."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(len(x), dtype=float)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / counts)[inv]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def cell_obs(env: SimpleGridEnv, pair, device) -> tuple[list, torch.Tensor]:
    """Observations with the agent on every free cell c != goal, within one real episode.

    The observation also marks the episode's start cell, so start AND goal stay fixed (from
    a real val pair) and only the agent moves -- exactly the states that episode can be in.
    """
    env.reset(options=pair_options(pair))
    goal = env.goal_xy
    cells = [(int(r), int(c)) for r, c in zip(*np.nonzero(env.obstacles == 0)) if (r, c) != goal]
    obs = []
    for c in cells:
        env.agent_xy = c
        obs.append(to_obs(env))
    return cells, torch.tensor(np.stack(obs), dtype=torch.float32, device=device)


@torch.no_grad()
def cell_embeddings(env: SimpleGridEnv, actor, pair, device) -> dict:
    """phi(agent on cell c) for every free cell c != goal, within one real episode."""
    cells, obs = cell_obs(env, pair, device)
    return dict(zip(cells, actor.embed(obs).cpu().numpy()))


@torch.no_grad()
def layer_features(actor, obs: torch.Tensor) -> dict:
    """Every readout of the actor for ``obs``, in eval mode (no parameter or buffer changes).

    cnn        raw CNN features (flattened)
    pos_agent  the agent's sinusoidal position encoding alone (what the actor is told about
               where the agent is; the goal's encoding is constant within one episode)
    cnn+pos    CNN + agent/goal position encodings: the input to the linear heads
    h<i>_<d>   head 0 after hidden layer i (after its activation), d-dim; the last one is
               exactly Actor.embed (T5)
    h<i>pre_<d> the same layer before its activation (the leaky ReLU bends what it passes)
    z_out      head 0's output: the latent z the decoder is conditioned on
    """
    was_training = actor.training
    actor.eval()
    try:
        cnn = actor.cnn(obs).flatten(1)
        x = actor._create_agent_goal_pe_features(obs, cnn)
        feats = {"cnn": cnn, "cnn+pos": x}
        if actor.use_position_encoding:
            feats["pos_agent"] = x[:, cnn.shape[1]: cnn.shape[1] + actor.embedding_dim]
        head = list(actor.linear_heads[0])
        h, i = x, 0
        for j, module in enumerate(head):
            h = module(h)
            if isinstance(module, torch.nn.Linear) and j < len(head) - 1:
                feats[f"h{i + 1}pre_{h.shape[1]}"] = h
            if not isinstance(module, (torch.nn.Linear, torch.nn.BatchNorm1d)):
                i += 1
                feats[f"h{i}_{h.shape[1]}"] = h
        feats["z_out"] = h  # last module is the final Linear
        return feats
    finally:
        actor.train(was_training)


DISTANCES = ("euclid", "cosine", "l1", "z-euclid", "z-cosine")


def pair_distances(f: torch.Tensor, kind: str) -> np.ndarray:
    """(n, n) distance matrix between the rows of ``f``.

    euclid / l1  plain L2 / L1 distance
    cosine       1 - cos
    z-*          the same after z-scoring each feature dimension over the n rows (the cells of
                 one episode), so a few high-variance dimensions can't drown the rest out.
                 Constant dimensions are left at 0. At run time the mean/std would come from
                 rollouts, fitted once.
    """
    f = f.double()
    if kind.startswith("z-"):
        sd = f.std(dim=0, keepdim=True)
        f = (f - f.mean(dim=0, keepdim=True)) / torch.where(sd > 0, sd, torch.ones_like(sd))
        kind = kind[2:]
    if kind == "euclid":
        return torch.cdist(f, f).cpu().numpy()
    if kind == "l1":
        return torch.cdist(f, f, p=1).cpu().numpy()
    fn = torch.nn.functional.normalize(f, dim=1)
    return (1.0 - fn @ fn.T).cpu().numpy()


def step_stats(steps: np.ndarray, d: np.ndarray, local_max: int) -> dict:
    """The part-1 measures for one (readout, distance) combination."""
    local = steps <= local_max
    ks = np.arange(1, int(steps.max()) + 1)
    med = np.array([np.median(d[steps == k]) if np.any(steps == k) else np.nan for k in ks])
    flat = [k for k in ks[1:] if not med[k - 1] > med[k - 2]]
    far = d[steps >= 10]
    m1 = float(med[0])
    return {"rho_local": spearman(steps[local], d[local]), "rho_all": spearman(steps, d),
            "m1": m1, "grows_until": int(flat[0] - 1) if flat else int(ks[-1]),
            "m1_over_far": m1 / float(np.median(far)) if len(far) else float("nan")}


def plot(steps: np.ndarray, l2: np.ndarray, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, series = "#fcfcfb", "#0b0b0b", "#52514e", "#2a78d6"
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130, facecolor=surface)
    ax.set_facecolor(surface)
    rng = np.random.default_rng(0)
    keep = rng.choice(len(steps), size=min(len(steps), 20000), replace=False)
    ax.scatter(steps[keep] + rng.uniform(-0.25, 0.25, len(keep)), l2[keep],
               s=8, color=series, alpha=0.15, linewidths=0)
    ks = np.unique(steps)
    med = [np.median(l2[steps == k]) for k in ks]
    ax.plot(ks, med, color=ink, linewidth=2)
    ax.annotate("median", (ks[-1], med[-1]), xytext=(6, 0), textcoords="offset points",
                color=ink, va="center", fontsize=9)
    ax.set_xlabel("BFS steps between the two cells", color=ink2)
    ax.set_ylabel("embedding distance ||φ(sᵢ) − φ(sⱼ)||", color=ink2)
    ax.set_title(title, color=ink, fontsize=10, loc="left")
    ax.grid(True, color="#e4e3df", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c8c2")
    ax.tick_params(colors=ink2, labelsize=9)
    fig.tight_layout()
    fig.savefig(path, facecolor=surface)
    plt.close(fig)


def main() -> None:
    cfg = tyro.cli(BfsCheckConfig)
    run_dir = Path(cfg.run_dir)
    out_dir = Path(cfg.out_dir) if cfg.out_dir else run_dir / "bfs_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    actor, decoder, gpt, _, _, val_pairs, device = load_models(cfg, run_dir)

    env = make_grid_env(cfg)
    steps_table = all_pairs_steps(env.obstacles)

    # ---- 1. does the embedding count steps? ----
    # One val pair per distinct goal, n_goals of them.
    by_goal = {}
    for pair in val_pairs:
        by_goal.setdefault((int(pair[1][0]), int(pair[1][1])), pair)
    goals = sorted(by_goal)
    random.Random(cfg.seed).shuffle(goals)
    goals = goals[: cfg.n_goals]
    rows = []
    for goal in goals:
        emb = cell_embeddings(env, actor, by_goal[goal], device)
        cells = list(emb)
        for i in range(len(cells)):
            for j in range(i + 1, len(cells)):
                k = steps_table.get((cells[i], cells[j]))
                if k is None:
                    continue
                rows.append((goal, cells[i], cells[j], k,
                             float(np.linalg.norm(emb[cells[i]] - emb[cells[j]]))))
    steps = np.array([r[3] for r in rows])
    l2 = np.array([r[4] for r in rows])
    local = steps <= cfg.local_max_steps
    rho_all, rho_local = spearman(steps, l2), spearman(steps[local], l2[local])
    per_step = float(np.median(l2 / steps))
    m1, m2 = float(np.median(l2[steps == 1])), float(np.median(l2[steps == 2]))
    # Where the distance stops growing: first k whose median is not above k-1's. Past it the
    # embedding no longer tells 6 steps from 12, so per-step ratios over all pairs are
    # dominated by that plateau -- errors are therefore converted with m1, not per_step.
    ks = np.arange(1, int(steps.max()) + 1)
    medians = np.array([np.median(l2[steps == k]) if np.any(steps == k) else np.nan for k in ks])
    flat = [k for k in ks[1:] if not medians[k - 1] > medians[k - 2]]
    grows_until = int(flat[0] - 1) if flat else int(ks[-1])

    with open(out_dir / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["goal", "cell_a", "cell_b", "bfs_steps", "emb_l2"])
        w.writerows(rows)
    plot(steps, l2,
         f"{cfg.obstacle_map}  ({len(goals)} goals, {len(rows):,} pairs)  "
         f"ρ(≤{cfg.local_max_steps} steps) = {rho_local:.2f}, ρ(all) = {rho_all:.2f}",
         out_dir / "steps_vs_l2.png")

    lines = [
        f"run: {run_dir}",
        f"map: {cfg.obstacle_map}   goals: {len(goals)}   pairs: {len(rows):,}",
        "",
        "1. Does the embedding count steps?",
        f"   Spearman, pairs <= {cfg.local_max_steps} steps:     {rho_local:.3f}   <- decides (the monitor's range)",
        f"   Spearman, all pairs:            {rho_all:.3f}",
        f"   median L2 grows up to:          {grows_until} steps, then flat",
        f"   median L2 at 1 step (m1):       {m1:.4f}   <- unit for 'steps' below",
        f"   median L2 at 2 steps (m2):      {m2:.4f}",
        f"   median L2 per BFS step:         {per_step:.4f}   (all pairs; plateau-dominated, not used)",
        "   median L2 by steps: " + ", ".join(
            f"{k}:{np.median(l2[steps == k]):.3f}" for k in range(1, min(int(steps.max()), 12) + 1)),
    ]

    # ---- 2. is the target accurate? ----
    head_path = Path(cfg.target_head_path) if cfg.target_head_path else run_dir / "target_head.pt"
    if head_path.is_file():
        head, meta = load_target_head(str(head_path), map_location=device)
        head.to(device)
        held = collect(cfg, val_pairs, actor, decoder, device)
        with torch.no_grad():
            h = plan_hidden(gpt, held["z"], held["plans"])
            e0, e_end = actor.embed(held["obs0"]), actor.embed(held["obs_end"])
            err = (head(h, e0) - e_end).norm(dim=-1).cpu().numpy()
            base = (e0 - e_end).norm(dim=-1).cpu().numpy()
        lines += [
            "",
            f"2. Is the target accurate?  head: {head_path} (mode {head.mode})",
            f"   held-out plans: {held['counts']}",
            f"   ||g_hat - phi(s_end)||  median {np.median(err):.4f}  "
            f"= {np.median(err) / m1:.2f} x m1",
            f"   baseline phi(s0)        median {np.median(base):.4f}  "
            f"= {np.median(base) / m1:.2f} x m1",
        ]
    else:
        lines += ["", f"2. skipped: no target head at {head_path} (run fit_target_head.py first)"]

    verdict = ("PROCEED to T8" if rho_local >= 0.7
               else "LOW -- distance does not count steps; open the temporal-distance task")
    lines += ["", f"Recommendation: Spearman(<= {cfg.local_max_steps} steps) {rho_local:.2f} -> {verdict}.",
              f"   candidate margin m: {m1:.4f} (1 step) .. {m2:.4f} (2 steps)"]

    # ---- 3. (--sweep) does any other readout of the actor count steps? ----
    if cfg.sweep:
        acc: dict = {}
        for goal in goals:
            cells, obs = cell_obs(env, by_goal[goal], device)
            n = len(cells)
            S = np.full((n, n), -1)
            for i in range(n):
                for j in range(i + 1, n):
                    S[i, j] = steps_table.get((cells[i], cells[j]), -1)
            iu = np.nonzero(S > 0)
            k = S[iu]
            for name, f in layer_features(actor, obs).items():
                for kind in DISTANCES:
                    d = pair_distances(f, kind)[iu]
                    a = acc.setdefault((name, int(f.shape[1]), kind), ([], []))
                    a[0].append(k)
                    a[1].append(d)
        table = []
        for (name, dim, kind), (ks_l, ds_l) in acc.items():
            st = step_stats(np.concatenate(ks_l), np.concatenate(ds_l), cfg.local_max_steps)
            table.append({"readout": name, "dim": dim, "distance": kind, **st})
        table.sort(key=lambda r: -r["rho_local"])
        with open(out_dir / "layers.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        lines += ["", "3. Sweep: every actor readout x distance, same cell pairs, sorted by rho(<= "
                  f"{cfg.local_max_steps} steps). m1/far = 1-step distance over the median at >= 10 "
                  "steps (lower = more range left for counting).",
                  f"   {'readout':<12}{'dim':>7}  {'distance':<9}{'rho<=5':>8}{'rho_all':>9}"
                  f"{'grows to':>10}{'m1/far':>8}"]
        lines += [f"   {r['readout']:<12}{r['dim']:>7}  {r['distance']:<9}{r['rho_local']:>8.3f}"
                  f"{r['rho_all']:>9.3f}{r['grows_until']:>10}{r['m1_over_far']:>8.2f}" for r in table]
        lines += ["   (part 1 above = h<last>, euclid. A readout other than that would also need its "
                  "own target head before T8.)"]

    summary = "\n".join(lines)
    print(summary)
    (out_dir / "summary.txt").write_text(summary + "\n")
    print(f"\nwrote {out_dir}/pairs.csv, steps_vs_l2.png, summary.txt"
          + (", layers.csv" if cfg.sweep else ""))


if __name__ == "__main__":
    main()
