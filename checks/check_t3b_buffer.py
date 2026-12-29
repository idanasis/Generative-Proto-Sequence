"""T3 check, part B: plans cut by the monitor in TRAINING store only the actions that ran.

    python -u checks/check_t3b_buffer.py          (cluster, gps_env; ~minutes on CPU)

Two tiny training runs (1000 steps, no gradient updates: updates start after learning_starts = 1000, so
every plan is an exploration plan of mixed length) record every replay-buffer push, together
with how many actions of the current plan had actually run at that moment and whether that
plan ended the episode.

THE RULE: a push from a plan that did NOT end the episode holds no more actions than had run.
Before the fix, a cut plan's full-plan push stored the whole plan with the state after the cut.

Pushes from plans that DID end the episode (goal or step limit mid-plan) are excluded: there
the existing code stores the whole plan, un-run actions included. That's main's behaviour,
deliberately left as is (PHASE1_TASKS.md T10, "Known, left as is"). The check counts them and
requires that they exist -- which also shows the detector does catch un-run actions.

  1. monitor OFF     the rule holds (control for the bookkeeping itself).
  2. every_k = 3     the monitor fired; the rule holds; outside episode-ending plans no push
                     holds > 3 actions; cut plans are stored (pushes with exactly 3).

Also checked: every stored action tensor keeps the full padded shape.
Delete runs/check_t3b_* afterwards.
"""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import tyro  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

import gps_simplegrid_levels as gps  # noqa: E402
from generative.replanning import monitor as monitor_mod  # noqa: E402
from modules.replay_memory import ReplayMemory  # noqa: E402

CKPT = "generative/models/dense_autoencoder/gptVAE_l1_h2_e8_in10_lat16_var1_ep5000_seed42.pt"
BASE = [
    "--seed", "7", "--obstacle_map", "16x16_room_v1", "--random_action_prob", "0.25",
    "--initialize_decoder_from_pretrained", "--no-train_decoder_end_to_end",
    "--decoder_model_path", CKPT,
    "--decoder_n_layer", "1", "--decoder_n_head", "2", "--decoder_n_embd", "8",
    "--n_proto_plan_candidates", "1", "--start_level", "1", "--max_level", "14",
    "--train_dataset_size", "20", "--train_eval_dataset_size", "5",
    "--val_dataset_size", "5", "--test_dataset_size", "5",
    "--total_timesteps", "1000", "--learning_starts", "1000", "--total_steps_e", "1000",
    # val_eval_freq -1: train() then saves the models at the end, which its final test eval loads
    "--val_eval_freq", "-1", "--train_eval_freq", "100000",
    "--eval_test_dataset_during_training_freq", "-1",
]

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def n_actions(t: torch.Tensor, eos: int) -> int:
    """Actions before the first EOS in a stored action tensor (int or one-hot)."""
    seq = t.argmax(-1) if t.dim() > 1 else t
    seq = seq.flatten().tolist()
    return seq.index(eos) if eos in seq else len(seq)


def run(extra: list[str], tag: str):
    """Returns cfg, pushes [(action tensor, actions run so far in its plan, plan ended episode)], fires."""
    pushes, fires = [], [0]
    plan = {"ran": 0, "ended": False}
    orig_push, orig_should = ReplayMemory.push, monitor_mod.ReplanMonitor.should_replan
    orig_count, orig_ewc, orig_ewoc = gps.count_slips, gps.explore_with_critic, gps.explore_without_critic

    def new_plan(f):  # every plan here is an exploration plan: one call per plan
        def wrapped(*a, **k):
            plan["ran"], plan["ended"] = 0, False
            return f(*a, **k)
        return wrapped

    def count(infos):  # train() calls count_slips once per executed action
        plan["ran"] += 1
        plan["ended"] = plan["ended"] or "final_info" in infos or "final_observation" in infos
        return orig_count(infos)

    def push(self, *args):
        pushes.append((args[2].detach().cpu().clone(), plan["ran"], plan["ended"]))
        return orig_push(self, *args)

    def should(self, ctx, n):
        fire = orig_should(self, ctx, n)
        fires[0] += int(fire)
        return fire

    ReplayMemory.push = push
    monitor_mod.ReplanMonitor.should_replan = should
    gps.count_slips, gps.explore_with_critic = count, new_plan(orig_ewc)
    gps.explore_without_critic = new_plan(orig_ewoc)
    try:
        cfg = tyro.cli(gps.Config, args=BASE + extra)
        gps.set_seed(seed=cfg.seed, deterministic_torch=cfg.torch_deterministic)
        writer = SummaryWriter(f"runs/check_t3b_{tag}")  # creates runs/<run>/, where train() saves models
        gps.run_name = f"check_t3b_{tag}"  # eval_test_dataset reads this module global (set by __main__)
        gps.train(cfg, f"check_t3b_{tag}", writer, tempfile.mkdtemp())
        writer.close()
    finally:
        ReplayMemory.push, monitor_mod.ReplanMonitor.should_replan = orig_push, orig_should
        gps.count_slips, gps.explore_with_critic, gps.explore_without_critic = orig_count, orig_ewc, orig_ewoc
    return cfg, pushes, fires[0]


def split(pushes, eos):
    """(lengths outside episode-ending plans, rule violations there, un-run pushes in ending plans)."""
    lens, bad, ending_unrun = [], 0, 0
    for t, ran, ended in pushes:
        n = n_actions(t, eos)
        if ended:
            ending_unrun += int(n > ran)
            continue
        lens.append(n)
        bad += int(n > ran)
    return lens, bad, ending_unrun


cfg, off_pushes, _ = run([], "off")
eos = cfg.end_of_sequence_token
off_lens, off_bad, off_end = split(off_pushes, eos)
check("monitor off: no push stores an un-run action (outside episode-ending plans)",
      off_bad == 0, f"{len(off_lens)} pushes, {off_bad} violations; max {max(off_lens)} actions")

cfg, cut_pushes, fires = run(["--replan_monitor", "every_k", "--replan_every_k", "3"], "k3")
cut_lens, cut_bad, cut_end = split(cut_pushes, eos)
check("every_k=3: the monitor fired in training", fires > 0, f"{fires} cuts")
check("every_k=3: no push stores an un-run action (outside episode-ending plans)",
      cut_bad == 0, f"{len(cut_lens)} pushes, {cut_bad} violations")
check("every_k=3: outside episode-ending plans no push holds > 3 actions",
      max(cut_lens) <= 3, f"max {max(cut_lens)} actions")
check("every_k=3: some pushes hold exactly 3 (cut plans are stored, not dropped)",
      sum(n == 3 for n in cut_lens) > 0, f"{sum(n == 3 for n in cut_lens)} pushes with 3")
check("episode-ending plans do store un-run actions (main's known behaviour; detector works)",
      off_end + cut_end > 0, f"off {off_end}, every_k=3 {cut_end} such pushes")
shapes = {tuple(t[0].shape) for t in off_pushes + cut_pushes}
check("every stored action tensor has the same padded shape", len(shapes) == 1, f"{shapes}")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
