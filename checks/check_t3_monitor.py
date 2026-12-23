"""T3 check, part A: ReplanMonitor's rule and guards (pure Python, seconds, no env/torch).

    python checks/check_t3_monitor.py

The end-to-end checks (every_k=1 makes SGF ~ episode length; oracle_slip never false-alarms)
run through eval_checkpoint.py -- see closed-loop-integration.md, T3.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generative.replanning.monitor import (ReplanMonitor, Signal, make_monitor,  # noqa: E402
                                           register_signal)

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def run(mon: ReplanMonitor, plan_len: int, steps: list[dict], start_xy=(0, 0)):
    """Feed step contexts; return the 1-based step at which it fired, or None."""
    mon.start(list(range(plan_len)), {"agent_xy": start_xy, "obs": None})
    for n, ctx in enumerate(steps, start=1):
        if mon.should_replan(ctx, n):
            return n
    return None


def clean(n, start=(0, 0)):
    """n steps moving right, no slips, no revisits."""
    return [{"agent_xy": (start[0], start[1] + i + 1), "slipped": False, "obs": None} for i in range(n)]


# off / every_k
check("make_monitor: off -> None (no code path change)",
      make_monitor(type("C", (), {"replan_monitor": "off"})()) is None)
check("every_k k=1 fires after action 1", run(ReplanMonitor("every_k", every_k=1), 4, clean(4)) == 1)
check("every_k k=2 fires after action 2", run(ReplanMonitor("every_k", every_k=2), 4, clean(4)) == 2)
check("every_k never fires after the plan's last action",
      run(ReplanMonitor("every_k", every_k=3), 3, clean(3)) is None)
check("every_k=1 on a 1-action plan: no fire (nothing to cut)",
      run(ReplanMonitor("every_k", every_k=1), 1, clean(1)) is None)

# oracle_slip with and without guards
slip_at_2 = clean(5)
slip_at_2[1]["slipped"] = True
check("oracle_slip, warmup 0 / debounce 1: fires on the slip step",
      run(ReplanMonitor("oracle_slip", warmup=0, debounce=1), 6, slip_at_2) == 2)
check("oracle_slip, no slip: never fires",
      run(ReplanMonitor("oracle_slip", warmup=0, debounce=1), 6, clean(5)) is None)
check("oracle_slip, debounce 2: fires one step later (condition held twice)",
      run(ReplanMonitor("oracle_slip", warmup=0, debounce=2), 6, slip_at_2) == 3)
check("oracle_slip, warmup 3: waits until after action 3",
      run(ReplanMonitor("oracle_slip", warmup=3, debounce=1), 6, slip_at_2) == 4)
check("oracle_slip, margin 1: one slip is not enough",
      run(ReplanMonitor("oracle_slip", warmup=0, debounce=1, margin=1.0), 6, slip_at_2) is None)
two_slips = clean(5)
two_slips[0]["slipped"] = two_slips[2]["slipped"] = True
check("oracle_slip, margin 1: two slips are",
      run(ReplanMonitor("oracle_slip", warmup=0, debounce=1, margin=1.0), 6, two_slips) == 3)
check("signal state updates during warm-up (slip at step 1 counted at step 3)",
      run(ReplanMonitor("oracle_slip", warmup=2, debounce=1), 6,
          [dict(clean(1)[0], slipped=True)] + clean(4)[1:]) == 3)

# revisits
back = [{"agent_xy": (0, 1), "slipped": False, "obs": None},
        {"agent_xy": (0, 0), "slipped": False, "obs": None},   # re-enters the start cell
        {"agent_xy": (0, 1), "slipped": False, "obs": None}]
check("revisits fires on re-entering a cell (start cell counts)",
      run(ReplanMonitor("revisits", warmup=0, debounce=1), 5, back) == 2)
check("revisits, straight path: never fires",
      run(ReplanMonitor("revisits", warmup=0, debounce=1), 5, clean(4)) is None)

# state resets between plans
mon = ReplanMonitor("oracle_slip", warmup=0, debounce=1)
run(mon, 6, slip_at_2)
check("fired resets at the next plan's start", run(mon, 6, clean(5)) is None and not mon.fired)

# pluggable: a registered signal drives the same rule
class Dist(Signal):
    def start(self, ctx):
        return 5.0

    def value(self, ctx):
        return ctx["d"]


register_signal("toy_dist", Dist)
d_steps = [{"agent_xy": (0, 0), "slipped": False, "obs": None, "d": d} for d in (4.0, 5.2, 6.0, 6.5)]
check("registered signal: fires when d_t - d_0 > margin, with debounce",
      run(ReplanMonitor("toy_dist", warmup=0, margin=0.5, debounce=2), 6, d_steps) == 4)

# bad config
for bad in ({"mode": "nope"}, {"mode": "every_k", "every_k": 0}, {"mode": "oracle_slip", "debounce": 0}):
    try:
        ReplanMonitor(**bad)
        ok = False
    except ValueError:
        ok = True
    check(f"rejects {bad}", ok)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
