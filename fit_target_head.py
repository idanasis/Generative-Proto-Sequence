"""Fit the Option A target head (Phase 1, T6) on a trained checkpoint.

Rolls the trained actor + frozen decoder out open loop, collects
(start obs, z, executed plan, end obs), and trains ``TargetHead`` with MSE between g_hat and
``Actor.embed(end obs)`` (the embedding is a fixed target; the actor and decoder never
train). Reports held-out error against the "nothing moves" baseline g_hat = phi(s0).

    python fit_target_head.py \\
        --run_dir runs/SimpleGrid-v0__gps_simplegrid_levels__sage-dragon-136 \\
        --obstacle_map 16x16_room_v1 \\
        --decoder_model_path generative/models/dense_autoencoder/gptVAE_l1_h2_e8_in10_lat16_var1_ep5000_seed42.pt \\
        --decoder_n_layer 1 --decoder_n_head 2 --decoder_n_embd 8 \\
        --train_dataset_size 100 --val_dataset_size 100 --n_proto_plan_candidates 1

Pass the training run's shape and split flags (map, dataset sizes, levels, decoder_*,
actor_*, seed), as for ``eval_checkpoint.py``.

Data: fit on rollouts from the **train** pairs, report on rollouts from the **val** pairs
(disjoint pairs, so the held-out number is honest). Collection is noise-free by default
(``--collect_random_action_prob 0``): the head must learn where a plan *should* end, and
with noise the executed end is not that. Only plans whose every action was executed are
used; a plan cut by reaching the goal (or the step limit) has no "intended end" observed.

``--z_source encoder`` (T10f) fits the head the way T10d's online head works, for checkpoints
trained with ``embedding_a``: z = the VAE encoder's mean of the plan (not the actor's z),
mode ``hidden+start`` only, and m1 = mean one-step distance in phi over the collected steps
(the online head's margin unit). Saved with meta ``online_style=True`` and ``m1``; evaluate it
with ``eval_checkpoint.py --online_head_path``. Default output <run_dir>/target_head_refit.pt.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

import gps_simplegrid_levels as gps
from gps_simplegrid_levels import Config, dataset_setup, get_device, set_seed
from generative.models.actor_cnn import Actor
from generative.models.dense_autoencoder.decoder_utils import get_decoder_api
from generative.models.dense_autoencoder.dense_var_auto_encoder_vin_1 import DenseVAE
from generative.replanning.target_head import (MODES, TargetHead, plan_hidden,
                                               save_target_head)
from gym_simplegrid.envs.simple_grid_levels import SimpleGridEnv


@dataclass
class FitConfig(Config):
    run_dir: str = ""
    """runs/<run_name> holding the trained 'actor' state dict"""
    rollouts_per_pair: int = 5
    """episodes per start/goal pair; >1 only adds data when plans are sampled"""
    sample_plans: bool = True
    """decode plans by sampling (Gumbel, as in training) rather than argmax -- more varied
       plans and end states for the head to learn from"""
    collect_random_action_prob: float = 0.0
    """action noise during collection (0 = the plan's intended end is what is observed)"""
    fit_steps: int = 3000
    fit_lr: float = 1e-2
    out_path: str = ""
    """where to save the head; default <run_dir>/target_head.pt (target_head_refit.pt for
       --z_source encoder)"""
    z_source: str = "actor"
    """actor: z = the actor's latent (T6/T9). encoder: z = VAE encoder mean of the plan, as
       the T10d online head uses -- for checkpoints trained with embedding_a (T10f)"""


def to_obs(env: SimpleGridEnv) -> np.ndarray:
    return env.encode().transpose(2, 0, 1)  # (H, W, 3) -> (3, H, W), as VecTransposeImage


def make_grid_env(cfg: Config, random_action_prob: float = 0.0) -> SimpleGridEnv:
    """A bare SimpleGridEnv configured like training's ``make_env``.

    render_mode must be "rgb_array": reset() and step() always call render(), which raises
    for the constructor's default None. The env must also be reset before encode().
    Reward/encoding/observability settings come from cfg, as in make_env, so observations
    match training's. Noise is only what ``random_action_prob`` says (slippery and sticky
    actions stay off).
    """
    return SimpleGridEnv(obstacle_map=cfg.obstacle_map, max_level=cfg.max_level,
                         render_mode="rgb_array",
                         reward_strategy=cfg.reward_strategy,
                         observation_encoding_strategy=cfg.observation_encoding_strategy,
                         partial_observability_strategy=cfg.partial_observability_strategy,
                         view_radius=cfg.view_radius,
                         random_action_prob=random_action_prob,
                         max_steps=cfg.max_episode_steps)


def pair_options(pair) -> dict:
    """reset() options for a dataset entry (start, goal, level)."""
    start, goal, level = pair
    return {"start_loc": tuple(int(v) for v in start),
            "goal_loc": tuple(int(v) for v in goal), "level": int(level)}


@torch.no_grad()
def collect(cfg: FitConfig, pairs, actor: Actor, decoder, device) -> dict:
    """Open-loop rollouts. Returns tensors for complete plans plus counts."""
    env = make_grid_env(cfg, random_action_prob=cfg.collect_random_action_prob)
    obs0_l, obs_end_l, z_l, plans = [], [], [], []
    step_pre, step_post = [], []  # consecutive single-step observations (for m1, T10f)
    n_plans = n_cut = n_empty = 0
    for p_i, pair in enumerate(pairs):
        for r in range(cfg.rollouts_per_pair):
            env.reset(seed=cfg.seed + 1000 * p_i + r, options=pair_options(pair))
            steps, done = 0, False
            while not done and steps < cfg.max_episode_steps:
                obs0 = to_obs(env)
                z = actor(torch.tensor(obs0[None], dtype=torch.float32, device=device))
                z = z.reshape(-1, z.size(-1))[:1]  # head 0 (n_proto_plan_candidates = 1)
                one_hot, _ = decoder.gen_action_seq(gen_input=z, get_actions_as_one_hot=True,
                                                    deterministic_mode=not cfg.sample_plans)
                # Same trimming as eval_model: a leading EOS is replaced by the next token,
                # and an all-EOS plan becomes [DOWN] with invalid=True. Never empty.
                actions, invalid = DenseVAE.trim_action_sequence_from_eos_tokens(one_hot[0].argmax(-1))
                actions = [int(a) for a in actions.reshape(-1).tolist()]
                n_plans += 1
                n_empty += int(invalid)
                executed = 0
                for a in actions:
                    pre = to_obs(env)
                    _, _, done, _, _ = env.step(a)
                    if not done:
                        step_pre.append(pre)
                        step_post.append(to_obs(env))
                    steps += 1
                    executed += 1
                    if done or steps >= cfg.max_episode_steps:
                        break
                if executed < len(actions):
                    n_cut += 1
                    continue
                obs0_l.append(obs0)
                obs_end_l.append(to_obs(env))
                z_l.append(z[0])
                plans.append(actions)
    return {
        "obs0": torch.tensor(np.stack(obs0_l), dtype=torch.float32, device=device),
        "obs_end": torch.tensor(np.stack(obs_end_l), dtype=torch.float32, device=device),
        "z": torch.stack(z_l),
        "plans": plans,
        "step_pre": step_pre, "step_post": step_post,
        "counts": {"plans": n_plans, "complete": len(plans), "cut": n_cut,
                   "invalid_all_eos": n_empty},
    }


def features(data: dict, actor: Actor, gpt) -> dict:
    return {
        "h": plan_hidden(gpt, data["z"], data["plans"]),
        "e0": actor.embed(data["obs0"]),
        "e_end": actor.embed(data["obs_end"]),
    }


def errors(pred: torch.Tensor, target: torch.Tensor) -> dict:
    d = (pred - target).norm(dim=-1)
    return {"mse": float(((pred - target) ** 2).mean()), "median_l2": float(d.median()),
            "mean_l2": float(d.mean())}


def train_head(h: torch.Tensor, e0: torch.Tensor, e_end: torch.Tensor, mode: str,
               cfg: "FitConfig", device) -> TargetHead:
    """Full-batch Adam on MSE(head(h, e0), e_end); the inputs are fixed (no_grad) tensors.

    Shared with slip_check.py, so every embedding space gets its head fitted the same way.
    """
    torch.manual_seed(cfg.seed)
    head = TargetHead(n_embd=h.size(1), emb_dim=e0.size(1), mode=mode).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=cfg.fit_lr)
    for _ in range(cfg.fit_steps):
        loss = ((head(h, e0) - e_end) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    head.eval()
    return head


def load_models(cfg: Config, run_dir: Path):
    """Trained actor + frozen decoder for ``run_dir``, plus the run's seed-matched split.

    Returns (actor, decoder ActionGen, gpt, decoder_src, train_pairs, val_pairs, device).
    Shared with bfs_check.py (T7).
    """
    if not (run_dir / "actor").is_file():
        raise SystemExit(f"missing {run_dir / 'actor'}")
    device = get_device(cfg)
    gps.run_name = run_dir.name

    set_seed(seed=cfg.seed, deterministic_torch=cfg.torch_deterministic)
    train_pairs, val_pairs, _, _ = dataset_setup(cfg, run_dir.name, max_level=cfg.max_level,
                                                 start_level=cfg.start_level)

    probe = make_grid_env(cfg)
    probe.reset(options=pair_options(train_pairs[0]))  # encode() needs start/goal set
    obs_shape = to_obs(probe).shape
    actor = Actor(n_input_channels=obs_shape[0], n_output_channels=cfg.actor_n_output_channels,
                  observation_shape=obs_shape[1:], noise=None,
                  linear_layers=cfg.actor_linear_layers,
                  linear_layers_activation=cfg.actor_linear_layers_activation_function,
                  use_batchnorm_linear_layers=cfg.actor_use_batchnorm_linear_layers,
                  num_heads=cfg.n_proto_plan_candidates,
                  pe_embedding_dim=cfg.pe_embedding_dim).to(device)
    actor.load_state_dict(torch.load(run_dir / "actor", map_location=device))
    actor.eval()

    decoder = get_decoder_api(
        decoder_model_path=cfg.decoder_model_path, decoder_seq_len=cfg.n_actions_in_seq,
        device=device, maze_n_actions=4, use_gumble_in_decoder=cfg.use_gumble_in_decoder,
        penalize_cyclic_position_revisits=False,
        deterministic_inference=cfg.deterministic_inference, load_pretrained_weights=False,
        decoder_n_layer=cfg.decoder_n_layer, decoder_n_head=cfg.decoder_n_head,
        decoder_n_embd=cfg.decoder_n_embd, decoder_z_all_positions=cfg.decoder_z_all_positions,
        decoder_dropout=cfg.decoder_dropout, decoder_use_cuda_graph=False)
    if (run_dir / "decoder").is_file():  # end-to-end runs save their own decoder
        decoder.model.load_state_dict(torch.load(run_dir / "decoder", map_location=device))
        decoder_src = str(run_dir / "decoder")
    else:
        decoder.model.load_state_dict(torch.load(cfg.decoder_model_path, map_location=device))
        decoder_src = cfg.decoder_model_path
    decoder.model.to(device).eval()
    for p in decoder.model.parameters():
        p.requires_grad_(False)
    gpt = decoder.model.decoder
    print(f"actor: {run_dir / 'actor'}\ndecoder: {decoder_src}")
    return actor, decoder, gpt, decoder_src, train_pairs, val_pairs, device


def main() -> None:
    cfg = tyro.cli(FitConfig)
    run_dir = Path(cfg.run_dir)
    t_start = time.time()
    actor, decoder, gpt, decoder_src, train_pairs, val_pairs, device = load_models(cfg, run_dir)

    fit_raw = collect(cfg, train_pairs, actor, decoder, device)
    held_raw = collect(cfg, val_pairs, actor, decoder, device)
    print(f"collected  fit (train pairs): {fit_raw['counts']}")
    print(f"collected  held-out (val pairs): {held_raw['counts']}")
    lengths = [len(p) for p in fit_raw["plans"]]
    print(f"plan length (complete, fit): mean {np.mean(lengths):.2f}, "
          f"min {min(lengths)}, max {max(lengths)}")

    online_style = cfg.z_source == "encoder"
    if online_style:  # T10f: z as the T10d online head computes it
        from generative.replanning.online_head import OnlineTargetHead
        enc = OnlineTargetHead(actor, decoder.model, cfg.n_actions_in_seq, cfg.end_of_sequence_token, device)
        for raw in (fit_raw, held_raw):
            raw["z"] = enc.encode_z(raw["plans"])
    elif cfg.z_source != "actor":
        raise SystemExit(f"--z_source must be actor or encoder, got {cfg.z_source!r}")

    fit, held = features(fit_raw, actor, gpt), features(held_raw, actor, gpt)

    m1 = None
    if online_style:
        pre = torch.tensor(np.stack(fit_raw["step_pre"]), dtype=torch.float32, device=device)
        post = torch.tensor(np.stack(fit_raw["step_post"]), dtype=torch.float32, device=device)
        m1 = float((actor.embed(post) - actor.embed(pre)).norm(dim=-1).mean())
        print(f"m1 (mean one-step phi distance, {len(pre)} steps): {m1:.4f}")

    report = {"baseline g=phi(s0)": errors(held["e0"], held["e_end"])}
    heads = {}
    for mode in (("hidden+start",) if online_style else MODES):
        head = train_head(fit["h"], fit["e0"], fit["e_end"], mode, cfg, device)
        with torch.no_grad():
            report[f"head {mode} (fit)"] = errors(head(fit["h"], fit["e0"]), fit["e_end"])
            report[f"head {mode} (held-out)"] = errors(head(held["h"], held["e0"]), held["e_end"])
        heads[mode] = head

    print(f"\n{'held-out unless marked':<34}{'mse':>10}{'median L2':>12}{'mean L2':>10}")
    for name, m in report.items():
        print(f"{name:<34}{m['mse']:>10.4f}{m['median_l2']:>12.4f}{m['mean_l2']:>10.4f}")

    best = min(heads, key=lambda m: report[f"head {m} (held-out)"]["mse"])
    base = report["baseline g=phi(s0)"]["mse"]
    best_mse = report[f"head {best} (held-out)"]["mse"]
    print(f"\nbest head: {best}  held-out mse {best_mse:.4f} = {best_mse / base:.2f} x baseline")

    default_name = "target_head_refit.pt" if online_style else "target_head.pt"
    out = Path(cfg.out_path) if cfg.out_path else run_dir / default_name
    save_target_head(heads[best], str(out), meta={
        "online_style": online_style, "m1": m1, "z_source": cfg.z_source,
        "run_dir": str(run_dir), "decoder": decoder_src, "obstacle_map": cfg.obstacle_map,
        "sample_plans": cfg.sample_plans, "rollouts_per_pair": cfg.rollouts_per_pair,
        "collect_random_action_prob": cfg.collect_random_action_prob,
        "counts_fit": fit_raw["counts"], "counts_held": held_raw["counts"], "report": report,
    })
    print(f"saved {out}   (total {time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
