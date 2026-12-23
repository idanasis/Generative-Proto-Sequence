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
                 debounce: int = 2, every_k: int = 1):
        if mode not in ("off", "every_k") and mode not in SIGNALS:
            raise ValueError(f"replan_monitor must be off, every_k or one of {sorted(SIGNALS)}; got {mode!r}")
        if every_k < 1 or debounce < 1 or warmup < 0:
            raise ValueError("need every_k >= 1, debounce >= 1, warmup >= 0")
        self.mode, self.warmup, self.margin = mode, warmup, margin
        self.debounce, self.every_k = debounce, every_k
        self.signal = SIGNALS[mode]() if mode in SIGNALS else None
        self.fired = False

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def start(self, plan_actions, ctx: dict) -> None:
        """Call once at plan start, before the first action."""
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


def make_monitor(cfg) -> ReplanMonitor | None:
    """The monitor for a Config, or None when replan_monitor is "off" (no code path changes)."""
    mode = getattr(cfg, "replan_monitor", "off")
    if mode == "off":
        return None
    return ReplanMonitor(mode, warmup=cfg.replan_warmup, margin=cfg.replan_margin,
                         debounce=cfg.replan_debounce, every_k=cfg.replan_every_k)
