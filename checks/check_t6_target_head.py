"""T6 plumbing check: return_hidden, plan_hidden indexing, TargetHead modes.

    python checks/check_t6_target_head.py

CPU, seconds, random weights. The fit itself (does the head beat g = phi(s0)?) is reported
by fit_target_head.py on a trained checkpoint, not here.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generative.models.dense_autoencoder.mingpt_decoder import GPT, GPTConfig  # noqa: E402
from generative.replanning.target_head import TargetHead, plan_hidden  # noqa: E402

torch.manual_seed(0)
results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


gpt = GPT(GPTConfig(n_layer=1, n_head=2, n_embd=8)).eval()  # the Phase 1 decoder shape
z = torch.randn(4, 16)
idx = torch.randint(0, 4, (4, 6))

# 1. return_hidden is additive: default return value unchanged.
with torch.no_grad():
    out_default = gpt(z, idx=idx)
    logits_h, loss_h, hidden = gpt(z, idx=idx, return_hidden=True)
check("forward default still returns 2 values", len(out_default) == 2)
check("logits identical with return_hidden", torch.equal(out_default[0], logits_h))
check("hidden shape (B, T+1, n_embd)", tuple(hidden.shape) == (4, 7, 8), f"{tuple(hidden.shape)}")
check("head(hidden) == logits", torch.allclose(gpt.head(hidden), logits_h, atol=1e-6))

with torch.no_grad():
    prefix = gpt.z_proj(z).unsqueeze(1)
    out_trunk = gpt._forward_trunk(prefix, position_offset=0)
    l3, _, h3 = gpt._forward_trunk(prefix, position_offset=0, return_hidden=True)
check("_forward_trunk default still returns 2 values", len(out_trunk) == 2)
check("_forward_trunk hidden consistent", torch.equal(out_trunk[0], l3) and h3.shape == (4, 1, 8))

# 2. plan_hidden picks position L per sample, and padding does not leak backwards.
plans = [[0, 1, 1], [2], [3, 3, 0, 1, 2], [1, 1]]
batched = plan_hidden(gpt, z, plans)
alone = torch.stack([plan_hidden(gpt, z[i:i + 1], [p])[0] for i, p in enumerate(plans)])
check("plan_hidden shape (B, n_embd)", tuple(batched.shape) == (4, 8))
check("batched (padded) == one-by-one (unpadded)", torch.allclose(batched, alone, atol=1e-6),
      f"max diff {float((batched - alone).abs().max()):.2e}")
with torch.no_grad():
    _, _, h_full = gpt(z[:1], idx=torch.tensor([plans[0]]), return_hidden=True)
check("index is the last action's position (L, not L-1 or padded end)",
      torch.allclose(alone[0], h_full[0, len(plans[0])], atol=1e-6))

# 3. TargetHead modes.
e0 = torch.randn(4, 32)
h_spec = TargetHead(n_embd=8, emb_dim=32, mode="hidden")
h_res = TargetHead(n_embd=8, emb_dim=32, mode="hidden+start")
check("mode 'hidden': 8 -> 32 = 288 params", sum(p.numel() for p in h_spec.parameters()) == 288)
check("mode 'hidden' output (B, 32)", tuple(h_spec(batched).shape) == (4, 32))
check("mode 'hidden+start' at init == phi(s0) baseline", torch.equal(h_res(batched, e0), e0))

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
