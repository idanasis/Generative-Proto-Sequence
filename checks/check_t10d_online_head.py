"""T10d check: the online target head trains, and embedding_a can't fire before it's ready.

    python -u checks/check_t10d_online_head.py    (cluster, gps_env; minutes on CPU)

One tiny training run with --replan_monitor embedding_a and no --target_head_path (so the
online head is used): 1,500 steps, learning_starts 300, batch 32, head warm-up 200 updates,
margin 0 (fires as soon as phi moves away from the target at all, so firing is likely).

Checks:
  - the head updated (> 0 updates), its loss went down (mean of the last 50 < first 50),
    m1 > 0, and it became ready;
  - the monitor never fired before the head was ready, and fired at least once after;
  - the run saved runs/<run>/target_head_online.pt.
Delete runs/check_t10d_* afterwards.
"""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tyro  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

import gps_simplegrid_levels as gps  # noqa: E402
from generative.replanning import monitor as monitor_mod  # noqa: E402
from generative.replanning import online_head as online_mod  # noqa: E402

CKPT = "generative/models/dense_autoencoder/gptVAE_l1_h2_e8_in10_lat16_var1_ep5000_seed42.pt"
ARGS = [
    "--seed", "7", "--obstacle_map", "16x16_room_v1", "--random_action_prob", "0.25",
    "--initialize_decoder_from_pretrained", "--no-train_decoder_end_to_end",
    "--decoder_model_path", CKPT,
    "--decoder_n_layer", "1", "--decoder_n_head", "2", "--decoder_n_embd", "8",
    "--n_proto_plan_candidates", "1", "--start_level", "1", "--max_level", "14",
    "--train_dataset_size", "20", "--train_eval_dataset_size", "5",
    "--val_dataset_size", "5", "--test_dataset_size", "5",
    "--total_timesteps", "1500", "--learning_starts", "300", "--total_steps_e", "300",
    "--batch_size", "32",
    "--val_eval_freq", "-1", "--train_eval_freq", "100000",
    "--eval_test_dataset_during_training_freq", "-1",
    "--replan_monitor", "embedding_a", "--replan_warmup", "0", "--replan_debounce", "1",
    "--replan_margin", "0", "--target_head_warmup_updates", "200",
]
RUN = "check_t10d_online"

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


losses, fires_before, fires_after = [], [0], [0]
orig_update = online_mod.OnlineTargetHead.update
orig_should = monitor_mod.ReplanMonitor.should_replan


def update(self, *a, **k):
    orig_update(self, *a, **k)
    losses.append(self.last_loss)


def should(self, ctx, n):
    fire = orig_should(self, ctx, n)
    head = monitor_mod.ONLINE.get("head")
    if fire:
        (fires_after if head is not None and head.ready else fires_before)[0] += 1
    return fire


online_mod.OnlineTargetHead.update = update
monitor_mod.ReplanMonitor.should_replan = should

cfg = tyro.cli(gps.Config, args=ARGS)
gps.set_seed(seed=cfg.seed, deterministic_torch=cfg.torch_deterministic)
writer = SummaryWriter(f"runs/{RUN}")  # creates runs/<run>/, where train() saves models
gps.run_name = RUN  # eval_test_dataset reads this module global (set by __main__)
gps.train(cfg, RUN, writer, tempfile.mkdtemp())
writer.close()

head = monitor_mod.ONLINE["head"]
check("head updated", head.n_updates > 0, f"{head.n_updates} updates")
first, last = sum(losses[:50]) / max(1, len(losses[:50])), sum(losses[-50:]) / max(1, len(losses[-50:]))
check("head loss went down (last 50 vs first 50 updates)", last < first, f"{first:.4f} -> {last:.4f}")
check("m1 estimated and > 0", head.m1 is not None and head.m1 > 0, f"m1={head.m1}")
check("head became ready", head.ready)
check("monitor never fired before the head was ready", fires_before[0] == 0, f"{fires_before[0]} early fires")
check("monitor fired after the head was ready (margin 0)", fires_after[0] > 0, f"{fires_after[0]} fires")
saved = ROOT / "runs" / RUN / "target_head_online.pt"
check("online head saved", saved.exists(), str(saved))

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
