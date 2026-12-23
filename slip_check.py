"""Slip-detection check (Phase 1, route 1): which signal fires after a slip and stays quiet otherwise?

T7 asked a proxy question -- does embedding distance count grid steps? The monitor only
needs a signal that rises once the agent has left its plan's track. This script measures
that directly, on one trained checkpoint, for every candidate signal at once.

1. Fit a target head (T6 code, mode hidden+start) in each embedding space, on noise-free
   open-loop rollouts from the train pairs.
2. Roll the agent out OPEN LOOP under action noise (default 0.25, T0's level) on the val
   pairs, with a bare env, recording every step's ground truth: did the executed move land
   where the intended move would have (`slipped`)?
3. At every step where the monitor could act (after action t of a plan of L, 1 <= t < L),
   compute each signal, and label the step 1 if any slip happened since the plan started
   (exactly T3's false-alarm definition, inverted).
4. Score each signal: ROC AUC, and the false-alarm rate at 50% / 80% detection.

Signals (higher = "replan"). Embedding signals are d_t - d_0, d = distance(e(s), g_hat), each
with its own target head fitted in that space:
  phi        e = Actor.embed (h3_32), Euclidean -- the current phi
  phi_cos    h3_32, cosine
  h1_cos     h1_512, cosine (T7 sweep round 1 best, rho ~0.5)
  h1_z       h1_512 z-scored, cosine
  h1pre_z    h1pre_512 z-scored, cosine (round 2 best, rho ~0.7)
             z-scoring uses statistics FIXED from the noise-free train rollouts (not per
             episode -- that was the T7 sweep's peek)
  pos_agent  the agent's coordinate encoding, Euclidean (grid-only reference, not a candidate)
  surprise   Q(s0, plan) - [rewards so far + Q(s_t, remaining actions)]; uses the critic only
  revisits   cells re-entered within the current plan so far (the cycle-stop signal)

Oracle diagnostics, per embedding (not deployable -- they use the noise-free intended path,
computed with step()'s own rule from the plan's start cell):
  <emb>@end*   the end-state rule with g_hat replaced by e(true intended end state)
               -> if this is high and <emb> is not, the TARGET HEAD is the bottleneck
  <emb>@step*  ||e(s_t) - e(intended state at step t)||, a per-step check with a PERFECT
               predictor. AUC ~1.0 for ANY embedding by construction: "slipped" means the
               agent is off its intended cell, so the two observations differ (distance > 0)
               exactly then. It is a sanity row and the ceiling of a per-step rule, NOT a
               test of the embedding. Whether a per-step rule works depends on how a
               learned predictor's error compares with the 1-cell distance (Option B).

Raw signal quality only: no warm-up / margin / debounce guards (those are T3/T8).

    python slip_check.py --run_dir runs/<run> --obstacle_map 16x16_room_v1 <same flags as fit_target_head.py>

Writes <out_dir>/steps.csv and <out_dir>/summary.txt.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

from bfs_check import layer_features, ranks
from fit_target_head import (FitConfig, collect, load_models, make_grid_env, pair_options,
                             to_obs, train_head)
from generative.models.critic_cnn import Critic
from generative.models.dense_autoencoder.dense_var_auto_encoder_vin_1 import DenseVAE
from generative.replanning.target_head import plan_hidden


@dataclass
class SlipConfig(FitConfig):
    noise: float = 0.25
    """random_action_prob for the evaluation rollouts (T0 trained and tested at 0.25)"""
    rollouts_per_pair: int = 3
    """noisy episodes per val pair (also used for the noise-free head-fitting rollouts)"""
    out_dir: str = ""
    """default <run_dir>/slip_check"""


# ---------------------------------------------------------------- embeddings
class Embedding:
    """One embedding space: a feature function, a distance, and (after fit) a target head."""

    def __init__(self, name: str, readout: str, distance: str, zscore: bool):
        self.name, self.readout, self.distance, self.zscore = name, readout, distance, zscore
        self.mean = self.std = self.head = None

    @torch.no_grad()
    def raw(self, actor, obs: torch.Tensor) -> torch.Tensor:
        out = []
        for chunk in torch.split(obs, 2048):
            out.append(layer_features(actor, chunk)[self.readout])
        return torch.cat(out)

    def fit_stats(self, x: torch.Tensor) -> None:
        if self.zscore:
            sd = x.std(dim=0, keepdim=True)
            self.mean, self.std = x.mean(dim=0, keepdim=True), torch.where(sd > 0, sd, torch.ones_like(sd))

    def __call__(self, actor, obs: torch.Tensor) -> torch.Tensor:
        x = self.raw(actor, obs)
        return (x - self.mean) / self.std if self.zscore else x

    def dist(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.distance == "euclid":
            return (a - b).norm(dim=-1)
        return 1.0 - torch.nn.functional.cosine_similarity(a, b, dim=-1)


EMBEDDINGS = [
    Embedding("phi", "h3_32", "euclid", zscore=False),           # current phi (T5/T6)
    Embedding("phi_cos", "h3_32", "cosine", zscore=False),       # same space, cosine
    Embedding("h1_cos", "h1_512", "cosine", zscore=False),       # sweep round 1 best (~0.5)
    Embedding("h1_z", "h1_512", "cosine", zscore=True),          # round 2 runner-up
    Embedding("h1pre_z", "h1pre_512", "cosine", zscore=True),    # round 2 best (~0.7)
    Embedding("pos_agent", "pos_agent", "euclid", zscore=False),  # grid-only reference
]


# ---------------------------------------------------------------- noisy rollouts
def intended_cell(env, action: int, frm: tuple | None = None) -> tuple:
    """Where `action` would move the agent from `frm` (default: its current cell) with no
    noise: SimpleGridEnv.step's own rule. Pure arithmetic, no RNG draw."""
    r, c = env.agent_xy if frm is None else frm
    dr, dc = env.MOVES[action]
    tr, tc = r + dr, c + dc
    return (tr, tc) if env.is_in_bounds(tr, tc) and env.is_free(tr, tc) else (r, c)


def obs_with_agent_at(env, cell: tuple) -> np.ndarray:
    """The observation this episode would show with the agent on `cell` (start and goal
    unchanged). Restores the agent's real position; no step, no RNG draw."""
    real = env.agent_xy
    env.agent_xy = cell
    try:
        return to_obs(env)
    finally:
        env.agent_xy = real


@torch.no_grad()
def noisy_rollouts(cfg: SlipConfig, pairs, actor, decoder, device) -> list[dict]:
    """Open-loop episodes under noise; one record per plan with per-step ground truth."""
    env = make_grid_env(cfg, random_action_prob=cfg.noise)
    plans = []
    skipped = {"invalid_all_eos": 0, "leading_eos": 0}
    for p_i, pair in enumerate(pairs):
        for r in range(cfg.rollouts_per_pair):
            env.reset(seed=cfg.seed + 7919 + 1000 * p_i + r, options=pair_options(pair))
            steps, done = 0, False
            while not done and steps < cfg.max_episode_steps:
                obs0 = to_obs(env)
                z = actor(torch.tensor(obs0[None], dtype=torch.float32, device=device))
                z = z.reshape(-1, z.size(-1))[:1]
                one_hot, _ = decoder.gen_action_seq(gen_input=z, get_actions_as_one_hot=True,
                                                    deterministic_mode=not cfg.sample_plans)
                raw_tokens = one_hot[0].argmax(-1)
                leading_eos = bool(raw_tokens[0] == cfg.end_of_sequence_token)
                actions, invalid = DenseVAE.trim_action_sequence_from_eos_tokens(raw_tokens.clone())
                actions = [int(a) for a in actions.reshape(-1).tolist()]
                rec = {"obs0": obs0, "z": z[0], "one_hot": one_hot[0].float(), "actions": actions,
                       "cells": [env.agent_xy], "obs": [], "rewards": [], "slipped": [],
                       "usable": not (invalid or leading_eos)}
                skipped["invalid_all_eos"] += int(invalid)
                skipped["leading_eos"] += int(leading_eos and not invalid)
                # The plan's intended path from its start cell, ignoring noise. For the oracle
                # diagnostics: ideal_obs[t-1] = where the agent should be after action t,
                # ideal_end_obs = where the whole plan should end.
                ideal = env.agent_xy
                rec["ideal_obs"] = []
                for a in actions:
                    want = intended_cell(env, a)
                    ideal = intended_cell(env, a, frm=ideal)
                    rec["ideal_obs"].append(obs_with_agent_at(env, ideal))
                    _, reward, done, _, _ = env.step(a)
                    steps += 1
                    rec["obs"].append(to_obs(env))
                    rec["rewards"].append(float(reward))
                    rec["slipped"].append(env.agent_xy != want)
                    rec["cells"].append(env.agent_xy)
                    if done or steps >= cfg.max_episode_steps:
                        break
                for a in actions[len(rec["obs"]):]:  # finish the intended path if cut short
                    ideal = intended_cell(env, a, frm=ideal)
                rec["ideal_end_obs"] = obs_with_agent_at(env, ideal)
                plans.append(rec)
    print(f"noisy rollouts: {len(plans)} plans; excluded from scoring: {skipped} "
          "(raw tokens don't line up with the executed actions, so the critic suffix would be wrong)")
    return plans


# ---------------------------------------------------------------- scoring
def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC AUC via Mann-Whitney U with average ranks for ties."""
    pos, n_pos = labels == 1, int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = ranks(scores) + 1.0
    return float((r[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def fpr_at_tpr(scores: np.ndarray, labels: np.ndarray, tpr: float) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = np.quantile(pos, 1.0 - tpr)
    return float(np.mean(neg >= thr))


def critic_inputs(rec: dict, t: int, cfg: SlipConfig, eos_row: torch.Tensor) -> torch.Tensor:
    """One-hot of the remaining raw tokens from position t, EOS-padded to n_actions_in_seq --
    the same shape the move-start-point sub-sequences are pushed to the buffer with."""
    rest = rec["one_hot"][t:]
    pad = eos_row.repeat(cfg.n_actions_in_seq - rest.size(0), 1)
    return torch.cat([rest, pad]).flatten()


def main() -> None:
    cfg = tyro.cli(SlipConfig)
    run_dir = Path(cfg.run_dir)
    out_dir = Path(cfg.out_dir) if cfg.out_dir else run_dir / "slip_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    def stage(msg: str) -> None:
        print(f"[{time.time() - t_start:6.0f}s] {msg}", flush=True)

    stage("loading models and the seed-matched split")
    actor, decoder, gpt, _, train_pairs, val_pairs, device = load_models(cfg, run_dir)
    if cfg.include_actor_embedding_in_critic_input:
        raise SystemExit("include_actor_embedding_in_critic_input is not supported here: the "
                         "surprise signal passes a placeholder z to the critic.")

    critic = Critic(n_input_channels=3, observation_shape=(actor.observation_shape[0], actor.observation_shape[1]),
                    action_seq_dim=cfg.n_actions_in_seq * (cfg.action_space_size + 1)
                    + (cfg.actor_n_output_channels if cfg.include_actor_embedding_in_critic_input else 0),
                    linear_layers=cfg.critic_linear_layers,
                    linear_layers_activation=cfg.critic_linear_layers_activation_function,
                    use_batchnorm_linear_layers=cfg.critic_use_batchnorm_linear_layers,
                    include_actor_embedding_in_critic_input=cfg.include_actor_embedding_in_critic_input).to(device)
    critic.load_state_dict(torch.load(run_dir / "critic", map_location=device))
    critic.eval()

    # ---- 1. fit a target head in each embedding space (noise-free, train pairs) ----
    stage("noise-free rollouts for head fitting")
    fit = collect(cfg, train_pairs, actor, decoder, device)
    print(f"head-fitting rollouts (noise-free, train pairs): {fit['counts']}")
    h_fit = plan_hidden(gpt, fit["z"], fit["plans"])
    for emb in EMBEDDINGS:
        stage(f"fitting target head: {emb.name}")
        emb.fit_stats(torch.cat([emb.raw(actor, fit["obs0"]), emb.raw(actor, fit["obs_end"])]))
        emb.head = train_head(h_fit, emb(actor, fit["obs0"]), emb(actor, fit["obs_end"]),
                              "hidden+start", cfg, device)

    # ---- 2. noisy open-loop rollouts on val pairs ----
    stage(f"noisy rollouts (noise {cfg.noise})")
    plans = [p for p in noisy_rollouts(cfg, val_pairs, actor, decoder, device) if p["usable"]]

    # ---- 3. per-step signals at every step the monitor could act on ----
    eos_row = torch.zeros(cfg.action_space_size + 1, device=device)
    eos_row[cfg.end_of_sequence_token] = 1.0
    stage(f"computing signals for {len(plans)} plans")
    rows = []
    with torch.no_grad():
        h_all = plan_hidden(gpt, torch.stack([p["z"] for p in plans]), [p["actions"] for p in plans])
        for k, rec in enumerate(plans):
            n_exec = len(rec["obs"])
            ts = [t for t in range(1, n_exec + 1) if t < len(rec["actions"])]  # actions remain
            if not ts:
                continue
            obs0 = torch.tensor(rec["obs0"][None], dtype=torch.float32, device=device)
            obs_t = torch.tensor(np.stack([rec["obs"][t - 1] for t in ts]), dtype=torch.float32, device=device)
            ideal_t = torch.tensor(np.stack([rec["ideal_obs"][t - 1] for t in ts]), dtype=torch.float32, device=device)
            ideal_end = torch.tensor(rec["ideal_end_obs"][None], dtype=torch.float32, device=device)
            sig = {}
            for emb in EMBEDDINGS:
                e0, e_t = emb(actor, obs0), emb(actor, obs_t)
                g_hat = emb.head(h_all[k:k + 1], e0)
                sig[emb.name] = (emb.dist(e_t, g_hat) - emb.dist(e0, g_hat)).cpu().numpy()
                # Oracle 1: same end-state rule, but the TRUE intended end replaces the head's
                # guess -> isolates target-head error from the rule.
                g_true = emb(actor, ideal_end)
                sig[f"{emb.name}@end*"] = (emb.dist(e_t, g_true) - emb.dist(e0, g_true)).cpu().numpy()
                # Oracle 2: per-step check against where the agent should be NOW (Option B's
                # rule with a perfect predictor) -> can this embedding see the slip at all?
                sig[f"{emb.name}@step*"] = emb.dist(e_t, emb(actor, ideal_t)).cpu().numpy()
            dummy = torch.zeros(1, 1, cfg.actor_n_output_channels, device=device)
            q0 = critic(obs0, dummy, rec["one_hot"].flatten()[None]).item()
            suffixes = torch.stack([critic_inputs(rec, t, cfg, eos_row) for t in ts])
            q_t = critic(obs_t, dummy.repeat(len(ts), 1, 1), suffixes).view(-1).cpu().numpy()
            got = np.cumsum(rec["rewards"])[[t - 1 for t in ts]]
            sig["surprise"] = q0 - (got + q_t)
            seen, revisits, rev_at = {rec["cells"][0]}, 0, []
            for t in range(1, n_exec + 1):
                revisits += int(rec["cells"][t] in seen)
                seen.add(rec["cells"][t])
                rev_at.append(revisits)
            sig["revisits"] = np.array([rev_at[t - 1] for t in ts], dtype=float)
            slipped_so_far = np.cumsum(rec["slipped"]) > 0
            for i, t in enumerate(ts):
                rows.append({"plan": k, "t": t, "plan_len": len(rec["actions"]),
                             "slip_so_far": int(slipped_so_far[t - 1]),
                             "slip_now": int(rec["slipped"][t - 1]),
                             **{name: float(v[i]) for name, v in sig.items()}})

    # ---- 4. score ----
    stage("scoring")
    labels = np.array([r["slip_so_far"] for r in rows])
    names = [n for e in EMBEDDINGS for n in (e.name, f"{e.name}@end*", f"{e.name}@step*")] \
        + ["surprise", "revisits"]
    table = []
    for name in names:
        s = np.array([r[name] for r in rows])
        table.append((name, auc(s, labels), fpr_at_tpr(s, labels, 0.5), fpr_at_tpr(s, labels, 0.8),
                      float(np.mean(s[labels == 1] > 0)), float(np.mean(s[labels == 0] > 0))))
    with open(out_dir / "steps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = [
        f"run: {run_dir}",
        f"map: {cfg.obstacle_map}   noise: {cfg.noise}   plans scored: {len(plans)}   "
        f"monitor steps: {len(rows):,}   with a slip so far: {labels.mean():.1%}",
        "",
        "Signal quality (label = a slip has happened since this plan started; higher = replan).",
        "AUC 0.5 = chance, 1.0 = perfect. FA@50/80 = false-alarm rate on clean steps at the",
        "threshold that catches 50% / 80% of post-slip steps (lower is better). A count like",
        "revisits may be unable to reach 50% without firing everywhere (FA = 1.0). '>0' = the",
        "signal's natural threshold (distance grew / value dropped / any revisit): catch / FA.",
        "@end* = oracle end target (true intended end instead of the head's guess);",
        "@step* = per-step check against the true intended state (perfect predictor): ~1.0 for any",
        "embedding by construction -- a sanity row / ceiling only. Oracles are not deployable.",
        f"   {'signal':<16}{'AUC':>7}{'FA@50':>8}{'FA@80':>8}{'>0 catch':>10}{'>0 FA':>8}",
    ]
    lines += [f"   {n:<16}{a:>7.3f}{f50:>8.3f}{f80:>8.3f}{c0:>10.3f}{fa0:>8.3f}"
              + ("   (grid-only reference)" if n.startswith("pos_agent") else "")
              for n, a, f50, f80, c0, fa0 in sorted(table, key=lambda x: -x[1])]
    lines += ["", f"total {time.time() - t_start:.0f}s"]
    summary = "\n".join(lines)
    print(summary)
    (out_dir / "summary.txt").write_text(summary + "\n")
    print(f"wrote {out_dir}/steps.csv, summary.txt")


if __name__ == "__main__":
    main()
