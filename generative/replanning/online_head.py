"""Online target head for embedding_a in TRAINING (Phase 1, T10d).

T6's head is fitted once on a finished actor. In T10 the actor trains from scratch, so its
embedding phi keeps moving and a fixed head goes stale. Here the head trains alongside it:
one MSE step per replay batch the critic/actor already sampled (no extra buffer draw).

    input   decoder hidden at the plan's last action, h(z, plan), and phi(s0)
    target  phi(s_end)            (stop-gradient: the actor is never trained by this loss)
    head    TargetHead, mode "hidden+start" (zero-init residual: starts as g_hat = phi(s0))

Two choices that differ from T8/T9, both forced by training:

* **z = the VAE encoder's mean of the plan's actions**, not the actor's latent. Buffer
  entries don't carry the actor's z (sub-sequence entries store an uninitialised tensor
  unless include_actor_embedding_in_critic_input is on), and exploration plans never had
  one. Using the encoder's z for training AND at plan start keeps the two consistent.
* **Margin in units of m1**, a running estimate of one step's distance in phi (EMA over the
  batch's 1-action transitions). phi's scale drifts as the actor trains, so an absolute
  margin would mean something different at step 10k and step 1M. The signal is reported
  already divided by m1 (snapshotted at plan start), so `--replan_margin` is in steps.

Before `warmup_updates` head steps (and before m1 exists) the signal is constant 0, so the
monitor never fires: an untrained head would just cut plans at random.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from generative.replanning.monitor import Signal
from generative.replanning.target_head import TargetHead, plan_hidden


class OnlineTargetHead:
    def __init__(self, actor, vae, n_actions_in_seq: int, eos: int, device,
                 lr: float = 1e-3, warmup_updates: int = 2000, m1_ema: float = 0.01):
        self.actor, self.vae, self.device = actor, vae, device
        self.gpt = vae.decoder
        self.n_actions_in_seq, self.eos = n_actions_in_seq, eos
        self.lr, self.warmup_updates, self.m1_ema = lr, warmup_updates, m1_ema
        self.head: TargetHead | None = None  # built on the first update (needs phi's width)
        self.opt = None
        self.m1: float | None = None
        self.n_updates = 0
        self.last_loss = float("nan")

    @property
    def ready(self) -> bool:
        return self.head is not None and self.m1 is not None and self.n_updates >= self.warmup_updates

    # ------------------------------------------------------------------ helpers
    def phi(self, obs) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(obs) if not torch.is_tensor(obs) else obs,
                            dtype=torch.float32, device=self.device)
        return self.actor.embed(x.reshape(-1, *x.shape[-3:]))

    def tokens(self, plans: list[list[int]]) -> torch.Tensor:
        """Plans (EOS-trimmed) -> (B, n_actions_in_seq) int tokens, EOS-padded."""
        t = torch.full((len(plans), self.n_actions_in_seq), self.eos, dtype=torch.long, device=self.device)
        for i, p in enumerate(plans):
            if p:
                t[i, :len(p)] = torch.as_tensor(p[: self.n_actions_in_seq], dtype=torch.long, device=self.device)
        return t

    @torch.no_grad()
    def encode_z(self, plans: list[list[int]]) -> torch.Tensor:
        x = F.one_hot(self.tokens(plans), num_classes=self.vae.n_words).float().flatten(1)
        mean, _ = self.vae.encode(x)
        return mean

    def plans_from_stored(self, actions: torch.Tensor) -> list[list[int]]:
        """Stored buffer actions (B, T[, vocab]) -> EOS-trimmed plans (actions before the first EOS)."""
        ids = actions.argmax(-1) if actions.dim() == 3 else actions
        out = []
        for row in ids.long().tolist():
            out.append(row[: row.index(self.eos)] if self.eos in row else row)
        return out

    # ------------------------------------------------------------------ training
    def update(self, observations, next_observations, actions) -> None:
        """One MSE step on a replay batch (lists of tensors, as in Transition)."""
        obs = torch.stack(list(observations)).to(self.device)
        nxt = torch.stack(list(next_observations)).to(self.device)
        plans = self.plans_from_stored(torch.stack(list(actions)).to(self.device))
        keep = [i for i, p in enumerate(plans) if len(p) > 0]
        if not keep:
            return
        plans = [plans[i] for i in keep]
        idx = torch.as_tensor(keep, device=self.device)
        e0 = self.phi(obs)[idx]
        e1 = self.phi(nxt)[idx]
        if self.head is None:
            self.head = TargetHead(n_embd=self.gpt.config.n_embd, emb_dim=e0.shape[-1], mode="hidden+start").to(self.device)
            self.opt = torch.optim.Adam(self.head.parameters(), lr=self.lr)
        with torch.no_grad():
            h = plan_hidden(self.gpt, self.encode_z(plans), plans, pad_token=self.eos)
            one = torch.as_tensor([len(p) == 1 for p in plans], device=self.device)
            if one.any():
                step = (e1[one] - e0[one]).norm(dim=-1).mean().item()
                step = max(step, 1e-8)
                self.m1 = step if self.m1 is None else (1 - self.m1_ema) * self.m1 + self.m1_ema * step
        self.head.train()
        loss = F.mse_loss(self.head(h, e0), e1)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.head.eval()
        self.n_updates += 1
        self.last_loss = float(loss.item())


class OnlineEmbeddingTarget(Signal):
    """embedding_a with the online head: s_t = ||phi(s_t) - g_hat|| / m1 (m1 fixed at plan start).

    Constant 0 until the head is ready, so the monitor can't fire before then. `actor` is the
    network whose phi is compared -- the acting actor in training, the evaluated one in evals.
    """

    def __init__(self, online: OnlineTargetHead, actor=None):
        self.online = online
        self.actor = actor

    def _phi(self, obs) -> torch.Tensor:
        if self.actor is None or self.actor is self.online.actor:
            return self.online.phi(obs)
        x = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.online.device)
        return self.actor.embed(x.reshape(-1, *x.shape[-3:]))

    def start(self, ctx: dict) -> float:
        self.active = self.online.ready
        if not self.active:
            return 0.0
        plan = [int(a) for a in ctx["plan_actions"]]
        with torch.no_grad():
            e0 = self._phi(ctx["obs"])
            h = plan_hidden(self.online.gpt, self.online.encode_z([plan]), [plan], pad_token=self.online.eos)
            self.g_hat = self.online.head(h, e0)
            self.m1 = self.online.m1
            return float((e0 - self.g_hat).norm(dim=-1)) / self.m1

    def value(self, ctx: dict) -> float:
        if not self.active:
            return 0.0
        with torch.no_grad():
            return float((self._phi(ctx["obs"]) - self.g_hat).norm(dim=-1)) / self.m1
