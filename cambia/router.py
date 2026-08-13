"""Product-key router and its control variants (build-order stage 4; brief §4).

- product_key: q = x @ W_q^T (per-layer W_q default), split q1/q2; sub-keys K1 [n1, 128],
  K2 [n2, 128]; approximate top-k: top-8 of s1 x top-8 of s2 -> 64 candidates -> final
  top-8; gates = softmax over the selected 8. Balance machinery config-gated: BatchNorm
  on q, Switch-style aux loss over the 64-candidate softmax, router z-loss.
- hash: fixed random balanced top-8 assignment, deterministic, no params, fixed uniform
  gates (1/8 each).
- staged: product-key with k-means-initialized keys and a freeze-then-unfreeze schedule.
- none: dense-LoRA control (E=1, N=1) — no router at all.

All variants sit behind one interface so arms are configs, not code forks (brief §9).
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["HashRouter"]

_MIX_PRIME = 0x9E3779B1  # Fibonacci-hash constant; any odd 32-bit multiplier works


class HashRouter(nn.Module):
    """Fixed hidden-hash top-k assignment: deterministic, no params, uniform gates.

    One of the brief-§4 hash variants ("per token id or per hidden-hash").
    The bucket comes from the bit pattern of the token's hidden vector, so it is
    reproducible across runs and platforms; the k selected experts are consecutive
    ids mod E, which keeps per-token experts distinct and the marginal assignment
    balanced. Gates are exactly 1/k: with k a power of two the gated accumulation of
    identical lanes is EXACT in floating point, which anchor 4 exploits.

    Stage-3 interim scope: the product-key and staged variants land at stage 4 with
    router unit tests; this class already is the arm-3 control router.
    """

    def __init__(self, num_experts: int, top_k: int, seed: int = 0):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.seed = seed

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bits = x.detach().float().contiguous().view(torch.int32)  # [..., d] bit pattern
        mixed = (bits * _MIX_PRIME + self.seed).sum(dim=-1)  # int32 wraparound: fine
        base = mixed.abs() % self.num_experts  # [...]
        offsets = torch.arange(self.top_k, device=x.device)
        idx = (base.unsqueeze(-1) + offsets) % self.num_experts  # [..., k], distinct
        gates = torch.full(idx.shape, 1.0 / self.top_k, device=x.device, dtype=x.dtype)
        return idx.to(torch.int64), gates
