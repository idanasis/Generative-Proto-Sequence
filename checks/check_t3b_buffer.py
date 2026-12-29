"""T3 check, part B: plans cut by the monitor in TRAINING store only the actions that ran.

    python -u checks/check_t3b_buffer.py          (cluster, gps_env; ~minutes on CPU)

Two tiny training runs (1000 steps, no gradient updates: updates start after learning_starts = 1000, so
every plan is an exploration plan of mixed length) record every replay-buffer push:

  1. monitor OFF     -- control: some pushes hold > 3 actions (plans longer than 3 exist), so
                        check 2 can actually fail.
  2. every_k = 3     -- every plan longer than 3 is cut after action 3. Every push -- the
                        full-plan push, the end-point and start-point sub-sequence pushes --
                        must then hold <= 3 actions. Before the fix the full-plan push stored
                        the whole plan with the state after action 3.

Also checked: the monitor fired, and every stored action tensor keeps the full padded shape.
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
    pushes, fires = [], [0]
    orig_push, orig_should = ReplayMemory.push, monitor_mod.ReplanMonitor.should_replan

    def push(self, *args):
        pushes.append(args[2].detach().cpu().clone())
        return orig_push(self, *args)

    def should(self, ctx, n):
        fire = orig_should(self, ctx, n)
        fires[0] += int(fire)
        return fire

    ReplayMemory.push = push
    monitor_mod.ReplanMonitor.should_replan = should
    try:
        cfg = tyro.cli(gps.Config, args=BASE + extra)
        gps.set_seed(seed=cfg.seed, deterministic_torch=cfg.torch_deterministic)
        writer = SummaryWriter(f"runs/check_t3b_{tag}")  # creates runs/<run>/, where train() saves models
        gps.run_name = f"check_t3b_{tag}"  # eval_test_dataset reads this module global (set by __main__)
        gps.train(cfg, f"check_t3b_{tag}", writer, tempfile.mkdtemp())
        writer.close()
    finally:
        ReplayMemory.push, monitor_mod.ReplanMonitor.should_replan = orig_push, orig_should
    return cfg, pushes, fires[0]


cfg, off_pushes, _ = run([], "off")
eos = cfg.end_of_sequence_token
off_lens = [n_actions(t, eos) for t in off_pushes]
check("control (monitor off): some pushes hold > 3 actions, so the cut check can fail",
      max(off_lens) > 3, f"{len(off_pushes)} pushes, max {max(off_lens)} actions")

cfg, cut_pushes, fires = run(["--replan_monitor", "every_k", "--replan_every_k", "3"], "k3")
cut_lens = [n_actions(t, eos) for t in cut_pushes]
check("every_k=3: the monitor fired in training", fires > 0, f"{fires} cuts")
check("every_k=3: every push holds <= 3 actions (no un-run action stored)",
      max(cut_lens) <= 3, f"{len(cut_pushes)} pushes, max {max(cut_lens)} actions")
check("every_k=3: some pushes hold exactly 3 (cut plans are stored, not dropped)",
      sum(n == 3 for n in cut_lens) > 0, f"{sum(n == 3 for n in cut_lens)} pushes with 3")
shapes = {tuple(t.shape) for t in off_pushes + cut_pushes}
check("every stored action tensor has the same padded shape", len(shapes) == 1, f"{shapes}")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
