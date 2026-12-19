"""Target head, Option A (Phase 1, T6): predict the embedding of where a plan should end.

    g_hat = TargetHead(decoder hidden at the plan's last action [, phi(s0)])

The decoder stays frozen; only this head trains (``fit_target_head.py``). Its output lives
in the same space as ``Actor.embed`` (T5), so the monitor (T8) can compare it with phi(s_t).

"Last token" = the position of the plan's **last action**: prefix z sits at position 0 and
action i at position i + 1, so for a plan of L actions it is position L. That hidden state
has attended to z and the whole plan (it is the one that predicts EOS). A plan of 0 actions
reads position 0, the z prefix alone. Positions are looked up per sample, never "the last
slot of the padded sequence".
"""

from __future__ import annotations

import torch
import torch.nn as nn

MODES = ("hidden", "hidden+start")


class TargetHead(nn.Module):
    """Linear map from the decoder hidden state to the actor's embedding space.

    mode="hidden"       g_hat = W h + b                        (the task's spec, 8 -> 32)
    mode="hidden+start" g_hat = phi(s0) + W [h ; phi(s0)] + b  (residual on the start state)

    The residual mode is zero-initialised, so before training it predicts exactly the
    "nothing moves" baseline g_hat = phi(s0); training can only improve on it. It exists
    because h is only n_embd = 8 wide and may not carry where the plan *starts*.
    """

    def __init__(self, n_embd: int = 8, emb_dim: int = 32, mode: str = "hidden"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.n_embd = n_embd
        self.emb_dim = emb_dim
        in_dim = n_embd + (emb_dim if mode == "hidden+start" else 0)
        self.linear = nn.Linear(in_dim, emb_dim)
        if mode == "hidden+start":
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)

    def forward(self, hidden: torch.Tensor, start_emb: torch.Tensor | None = None) -> torch.Tensor:
        if self.mode == "hidden":
            return self.linear(hidden)
        if start_emb is None:
            raise ValueError("mode 'hidden+start' needs start_emb = Actor.embed(s0)")
        return start_emb + self.linear(torch.cat([hidden, start_emb], dim=-1))

    def config(self) -> dict:
        return {"n_embd": self.n_embd, "emb_dim": self.emb_dim, "mode": self.mode}


@torch.no_grad()
def plan_hidden(gpt: nn.Module, z: torch.Tensor, plans: list[list[int]], pad_token: int = 4) -> torch.Tensor:
    """Frozen decoder's hidden state at each plan's last action.

    gpt:   the ``mingpt_decoder.GPT`` (``decoder.model.decoder``); should be in eval mode.
    z:     ``(B, decoder_input_size)``, the latent the plan was decoded from.
    plans: B lists of action ids (EOS already trimmed), possibly of different lengths.

    Returns ``(B, n_embd)``. Plans are right-padded with ``pad_token`` (EOS) to a common
    length; attention is causal, so padding after position L never reaches position L.
    """
    lengths = torch.tensor([len(p) for p in plans], device=z.device)
    t_max = int(lengths.max().item()) if len(plans) else 0
    if t_max == 0:
        _, _, hidden = gpt(z, idx=None, return_hidden=True)  # (B, 1, n_embd)
        return hidden[:, 0]
    idx = torch.full((len(plans), t_max), pad_token, dtype=torch.long, device=z.device)
    for i, p in enumerate(plans):
        if p:
            idx[i, : len(p)] = torch.as_tensor(p, dtype=torch.long, device=z.device)
    _, _, hidden = gpt(z, idx=idx, return_hidden=True)  # (B, t_max + 1, n_embd)
    return hidden[torch.arange(len(plans), device=z.device), lengths]


def save_target_head(head: TargetHead, path: str, meta: dict) -> None:
    torch.save({"config": head.config(), "state_dict": head.state_dict(), "meta": meta}, path)


def load_target_head(path: str, map_location="cpu") -> tuple[TargetHead, dict]:
    ckpt = torch.load(path, map_location=map_location)
    head = TargetHead(**ckpt["config"])
    head.load_state_dict(ckpt["state_dict"])
    head.eval()
    return head, ckpt.get("meta", {})
