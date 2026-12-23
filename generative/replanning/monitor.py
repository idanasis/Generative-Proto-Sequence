"""Replanning monitor (Phase 1, T3): stop a plan early and replan from the current state.

After each executed action the monitor reads one number from a pluggable **signal**, s_t, and
fires when it has grown past a margin over its value at plan start:

    fire  iff  step > warmup  and  (s_t - s_0 > margin) held on `debounce` consecutive steps

One rule covers every signal:
  - a distance to the plan's target (T8):  d_t - d_0 > m        ("drifted off course")
  - oracle_slip: slips so far - 0 > 0      (diagnostic only: plumbing test, not a T8/T9 baseline)
  - revisits:    cells re-entered in this plan - 0 > 0
The test mode "every_k" bypasses the rule and fires after exactly k actions (k=1 = replan
every step, the most robust and most expensive reference).

The monitor never fires after a plan's last action: there is nothing left to cut, and the
plan ends normally. Signals are registered by name (SIGNALS), so T8 can add learned ones
without touching the execution loops.

Context dicts passed to signals:
  start:  {"agent_xy": (r, c), "obs": obs or None}
  step:   {"agent_xy": (r, c), "slipped": bool, "obs": obs or None}
"""

from __future__ import annotations


# ------------------------------------------------------------------------- signals
class Signal:
    """A per-step scalar. `start` returns s_0; `value` returns s_t (it may keep state)."""

    def start(self, ctx: dict) -> float:
        raise NotImplementedError

    def value(self, ctx: dict) -> float:
        raise NotImplementedError


class OracleSlip(Signal):
    """Slips since the plan started (ground truth from the env's `slipped`, T1).

    DIAGNOSTIC ONLY -- not deployable (the agent can't observe slips) and, by decision, not a
    baseline in T8/T9 results. Used to test the T3 plumbing: since it fires only after a slip,
    its false-alarm count must be exactly 0.
    """

    def start(self, ctx: dict) -> float:
        self.n = 0
        return 0.0

    def value(self, ctx: dict) -> float:
        self.n += int(bool(ctx.get("slipped", False)))
        return float(self.n)


class Revisits(Signal):
    """Cells re-entered within the current plan (the cycle-stop signal; grid-specific)."""

    def start(self, ctx: dict) -> float:
        self.seen = {tuple(ctx["agent_xy"])}
        self.n = 0
        return 0.0

    def value(self, ctx: dict) -> float:
        xy = tuple(ctx["agent_xy"])
        self.n += int(xy in self.seen)
        self.seen.add(xy)
        return float(self.n)


SIGNALS: dict[str, type] = {"oracle_slip": OracleSlip, "revisits": Revisits}


def register_signal(name: str, factory) -> None:
    """Add a signal (T8: learned ones). `factory()` must return a Signal."""
    SIGNALS[name] = factory


# ------------------------------------------------------------------------- monitor
class ReplanMonitor:
    def __init__(self, mode: str = "off", warmup: int = 2, margin: float = 0.0,
                 debounce: int = 2, every_k: int = 1, signal: Signal | None = None):
        if signal is None and mode not in ("off", "every_k") and mode not in SIGNALS:
            raise ValueError(f"replan_monitor must be off, every_k, embedding_a or one of "
                             f"{sorted(SIGNALS)}; got {mode!r}")
        if every_k < 1 or debounce < 1 or warmup < 0:
            raise ValueError("need every_k >= 1, debounce >= 1, warmup >= 0")
        self.mode, self.warmup, self.margin = mode, warmup, margin
        self.debounce, self.every_k = debounce, every_k
        self.signal = signal if signal is not None else (SIGNALS[mode]() if mode in SIGNALS else None)
        self.fired = False
        # Extra start context only the caller has (T8: the plan's latent z). Set it right
        # before the plan runs; start() merges and clears it.
        self.next_plan_ctx: dict = {}

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def start(self, plan_actions, ctx: dict) -> None:
        """Call once at plan start, before the first action."""
        ctx = {**self.next_plan_ctx, **ctx, "plan_actions": list(plan_actions)}
        self.next_plan_ctx = {}
        self.plan_len = len(plan_actions)
        self.streak = 0
        self.fired = False
        self.s0 = self.signal.start(ctx) if self.signal is not None else 0.0

    def should_replan(self, ctx: dict, n_executed: int) -> bool:
        """Call after each executed action; n_executed counts actions run so far (1-based).

        Returns True to cut the plan now. The signal is updated on every call (also during
        warm-up), so cumulative signals stay correct.
        """
        if self.mode == "off":
            return False
        if self.mode == "every_k":
            fire = n_executed == self.every_k
        else:
            s_t = self.signal.value(ctx)
            self.streak = self.streak + 1 if (s_t - self.s0) > self.margin else 0
            fire = n_executed > self.warmup and self.streak >= self.debounce
        fire = fire and n_executed < self.plan_len  # never after the last action
        self.fired = self.fired or fire
        return fire


class EmbeddingTarget(Signal):
    """Phase 1, Option A (T8): distance from the actual state to where THIS plan should end.

    At plan start:  g_hat = TargetHead(decoder hidden at the plan's last action, phi(s0))
                    s_0 = d_0 = ||phi(s0) - g_hat||
    After action t: s_t = d_t = ||phi(s_t) - g_hat||
    so the monitor fires on d_t - d_0 > m (plan doc 4.4). phi = Actor.embed (T5); the head is
    a T6 head fitted in phi space (fit_target_head.py -> <run_dir>/target_head.pt).
    Needs the plan's latent z in the start context (eval_model sets monitor.next_plan_ctx).
    """

    def __init__(self, actor, gpt, head, device):
        self.actor, self.gpt, self.head, self.device = actor, gpt, head, device

    def _phi(self, obs):
        import numpy as np
        import torch
        x = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.device)
        return self.actor.embed(x.reshape(-1, *x.shape[-3:]))

    def start(self, ctx: dict) -> float:
        import torch
        from generative.replanning.target_head import plan_hidden
        if "z" not in ctx:
            raise RuntimeError("embedding_a needs the plan's z: set monitor.next_plan_ctx = {'z': ...}")
        with torch.no_grad():
            z = torch.as_tensor(ctx["z"], dtype=torch.float32, device=self.device).reshape(1, -1)
            h = plan_hidden(self.gpt, z, [[int(a) for a in ctx["plan_actions"]]])
            e0 = self._phi(ctx["obs"])
            self.g_hat = self.head(h, e0) if self.head.mode == "hidden+start" else self.head(h)
            return float((e0 - self.g_hat).norm(dim=-1))

    def value(self, ctx: dict) -> float:
        import torch
        with torch.no_grad():
            return float((self._phi(ctx["obs"]) - self.g_hat).norm(dim=-1))


# Phase 1 (T10d): the online target head of the training run in this process, if any.
# train() sets ONLINE["head"]; make_monitor then builds embedding_a on it whenever
# --target_head_path is empty (training rollouts and the run's own evals alike).
ONLINE: dict = {}


def make_monitor(cfg, actor=None, decoder=None, device=None) -> ReplanMonitor | None:
    """The monitor for a Config, or None when replan_monitor is "off" (no code path changes).

    "embedding_a" also needs the actor, the decoder (ActionGen) and cfg.target_head_path.
    """
    mode = getattr(cfg, "replan_monitor", "off")
    if mode == "off":
        return None
    signal = None
    if mode == "embedding_a":
        from generative.replanning.target_head import load_target_head
        path = getattr(cfg, "target_head_path", "")
        if not path and ONLINE.get("head") is not None:
            from generative.replanning.online_head import OnlineEmbeddingTarget
            return ReplanMonitor(mode, warmup=cfg.replan_warmup, margin=cfg.replan_margin,
                                 debounce=cfg.replan_debounce, every_k=cfg.replan_every_k,
                                 signal=OnlineEmbeddingTarget(ONLINE["head"], actor))
        if not path:
            raise ValueError("replan_monitor embedding_a needs --target_head_path (a T6 head)")
        if actor is None or decoder is None:
            raise ValueError("replan_monitor embedding_a needs the actor and the decoder")
        head, _ = load_target_head(path, map_location=device)
        signal = EmbeddingTarget(actor, decoder.model.decoder, head.to(device), device)
    return ReplanMonitor(mode, warmup=cfg.replan_warmup, margin=cfg.replan_margin,
                         debounce=cfg.replan_debounce, every_k=cfg.replan_every_k, signal=signal)
