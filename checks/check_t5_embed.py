"""T5 check: Actor.embed() -- shape, read-only, batch norm in eval mode.

    python checks/check_t5_embed.py

CPU, a few seconds. Builds the actor the way gps_simplegrid_levels.py does for 16x16
(3 input channels, default linear layers [512, 128, 32], 1 head, PE dim 128) on random
weights; the properties checked do not depend on training.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generative.models.actor_cnn import Actor  # noqa: E402

H = W = 16
torch.manual_seed(0)


def make_obs(batch: int) -> torch.Tensor:
    """Grid observations with one agent (10) and one goal (8) in channel 0."""
    obs = torch.zeros(batch, 3, H, W)
    for b in range(batch):
        a, g = torch.randperm(H * W)[:2].tolist()
        obs[b, 0, a // W, a % W] = 10
        obs[b, 0, g // W, g % W] = 8
    return obs


def snapshot(m: torch.nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


# num_heads = n_proto_plan_candidates, which is 1 in every Phase 1 run (r0).
actor = Actor(n_input_channels=3, n_output_channels=16, observation_shape=(H, W), num_heads=1)
actor.train()
# A few training-mode passes so batch-norm running stats are not at their init values.
for _ in range(3):
    actor(make_obs(32))

obs = make_obs(64)
results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


# 1. Shape
emb = actor.embed(obs)
check("shape is (B, 32)", tuple(emb.shape) == (64, 32), f"got {tuple(emb.shape)}")
check("no grad attached", not emb.requires_grad)

# 2. Read-only: parameters AND batch-norm buffers unchanged, train mode restored
before = snapshot(actor)
actor.train()
actor.embed(obs)
after = snapshot(actor)
changed = [k for k in before if not torch.equal(before[k], after[k])]
check("embed changes no parameter or buffer", not changed, f"changed: {changed}" if changed else "")
check("train mode restored after embed", actor.training)
actor.eval()
actor.embed(obs)
check("eval mode restored after embed", not actor.training)

# 3. forward() unaffected by calling embed
actor.eval()
with torch.no_grad():
    f1 = actor(obs)
    actor.embed(obs)
    f2 = actor(obs)
check("forward output identical before/after embed", torch.equal(f1, f2))

# 4. Batch norm is in eval mode inside embed:
#    (a) a batch of 1 works (train-mode BatchNorm1d raises on batch size 1);
#    (b) a sample's embedding does not depend on the rest of its batch.
actor.train()
try:
    single = actor.embed(obs[:1])
    check("batch of 1 works (BN uses running stats)", True)
except ValueError as e:
    single = None
    check("batch of 1 works (BN uses running stats)", False, str(e))
if single is not None:
    check("embedding independent of batch mates",
          torch.allclose(single, actor.embed(obs)[:1], atol=1e-6))

# 5. It is head 0's last hidden layer: feeding embed's output through head 0's final
#    Linear reproduces head 0 of forward().
actor.eval()
with torch.no_grad():
    head0_out = actor(obs)[:, 0]
    via_embed = actor.linear_heads[0][-1](actor.embed(obs))
check("final Linear(embed) == forward head 0", torch.allclose(head0_out, via_embed, atol=1e-6))

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
