"""Routers (build-order stage 4; brief §4). One interface, four variants:

- ProductKeyRouter ("product_key"): q = W_q x split in halves; sub-keys K1 [n1, h],
  K2 [n2, h]; top-c per sub-space -> c*c candidates scored s1[i]+s2[j] -> final top-k;
  expert id = i * n2 + j; gates over the selected k scores. Selection is EXACT
  (identical to brute-force top-k over all E) whenever c >= k, up to fp ties: the
  true top-k of a separable sum must have i in top-k of s1 and j in top-k of s2, so
  the candidate grid contains it. It is genuinely approximate only when c < k
  (the nr16x8 design-law arm). Balance machinery is config-gated: BatchNorm on q
  (PEER/PKM trick); the Switch-style aux loss and z-loss consume the aux outputs
  (losses.py, stage 5).
- "staged": a ProductKeyRouter whose keys are k-means-initialized from probe hidden
  states (kmeans_init_keys_) and frozen for the first N tokens (freeze_/unfreeze_;
  the token schedule lives in the trainer).
- HashRouter ("hash"): fixed hidden-hash assignment, no params, uniform 1/k gates.
- DenseRouter ("none"): the dense-LoRA control — E=1, N=1, gate exactly 1.0.

Contract: forward(x) -> (idx [..., k] int64, gates [..., k] FLOAT32). Gates are
always fp32 regardless of trunk dtype: the collapsed forward accumulates the gated
lanes in fp32 and casts once, which keeps the zero-A identity bitwise even under
softmax gates on a bf16 trunk (DECISIONS #33).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from cambia.config import CambiaConfig

__all__ = [
    "DenseRouter",
    "HashRouter",
    "ProductKeyRouter",
    "kmeans_",
    "kmeans_init_keys_",
    "router_factory_from_config",
]

# Fibonacci-hash constant 0x9E3779B1 reinterpreted as int32 (fits; int32 multiply
# wraps correctly on MPS — int64 does not, see HashRouter.forward).
_MIX_PRIME32 = 0x9E3779B1 - 2**32


class HashRouter(nn.Module):
    """Fixed hidden-hash top-k assignment: deterministic, no params, uniform gates.

    One of the brief-§4 hash variants ("per token id or per hidden-hash"). The bucket
    comes from the bit pattern of the token's hidden vector, so it is reproducible
    across runs; the k selected experts are consecutive ids mod E (distinct, and
    marginally balanced). Gates are exactly 1/k in fp32: for k a power of two the
    gated accumulation of identical lanes is exact, which anchor 4 exploits.
    """

    def __init__(self, num_experts: int, top_k: int, seed: int = 0):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.seed = seed

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # All arithmetic stays below 2^31: MPS int64 modulo is WRONG above 2^32
        # (measured: 96% of tokens collapse into one bucket; DECISIONS #33). int32
        # multiply wraps correctly; remainder() before the sum keeps values small.
        bits = x.detach().float().contiguous().view(torch.int32)  # [..., d] bit pattern
        mixed = (bits * _MIX_PRIME32).remainder(65521).sum(dim=-1)  # <= d * 65520
        base = (mixed.remainder(1_000_003) * 31 + self.seed).remainder(self.num_experts)
        offsets = torch.arange(self.top_k, device=x.device)
        idx = (base.unsqueeze(-1) + offsets) % self.num_experts
        gates = torch.full(idx.shape, 1.0 / self.top_k, device=x.device, dtype=torch.float32)
        return idx.to(torch.int64), gates


class DenseRouter(nn.Module):
    """variant 'none': dense-LoRA control. One expert, gate exactly 1.0, no params."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (*x.shape[:-1], 1)
        idx = torch.zeros(shape, dtype=torch.int64, device=x.device)
        gates = torch.ones(shape, dtype=torch.float32, device=x.device)
        return idx, gates


class ProductKeyRouter(nn.Module):
    """Product-key top-k router (brief §4). Per-layer W_q; shared-W_q is stubbed."""

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int,
        sub_keys: tuple[int, int] = (32, 64),
        query_dim: int = 256,
        candidate_top_k: int = 8,
        query_batchnorm: bool = False,
        gate_norm: str = "softmax",
        device: Any = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        n1, n2 = sub_keys
        if n1 * n2 != num_experts:
            raise ValueError(f"sub_keys {n1}x{n2} != num_experts {num_experts}")
        if query_dim % 2 != 0:
            raise ValueError("query_dim must be even")
        self.num_experts, self.top_k = num_experts, top_k
        self.n1, self.n2 = n1, n2
        self.half = query_dim // 2
        self.candidate_top_k = candidate_top_k
        self.gate_norm = gate_norm
        self.w_q = nn.Linear(d_model, query_dim, bias=False, device=device, dtype=dtype)
        scale = self.half**-0.5
        self.k1 = nn.Parameter(torch.randn(n1, self.half, device=device, dtype=dtype) * scale)
        self.k2 = nn.Parameter(torch.randn(n2, self.half, device=device, dtype=dtype) * scale)
        self.bn = nn.BatchNorm1d(query_dim, device=device, dtype=dtype) if query_batchnorm else None
        self.capture_aux = False
        self.last_aux: dict[str, torch.Tensor] | None = None

    def freeze_(self) -> None:
        """Staged schedule: keys and query frozen (trainer flips at the token mark)."""
        for p in self.parameters():
            p.requires_grad_(False)

    def unfreeze_(self) -> None:
        for p in self.parameters():
            p.requires_grad_(True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Score in fp32: router math is tiny and gate sums must be fp32-tight.
        q = self.w_q(x.float())  # [..., 2h]
        if self.bn is not None:
            q = self.bn(q.reshape(-1, q.shape[-1])).view(q.shape)
        q1, q2 = q.split(self.half, dim=-1)
        s1 = q1 @ self.k1.T  # [..., n1]
        s2 = q2 @ self.k2.T  # [..., n2]
        c = self.candidate_top_k
        v1, i1 = s1.topk(c, dim=-1)
        v2, i2 = s2.topk(c, dim=-1)
        cand = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).flatten(-2)  # [..., c*c]
        top_v, top_pos = cand.topk(self.top_k, dim=-1)
        pos1 = top_pos // c
        pos2 = top_pos % c
        idx = i1.gather(-1, pos1) * self.n2 + i2.gather(-1, pos2)
        if self.gate_norm == "softmax":
            gates = torch.softmax(top_v, dim=-1)
        elif self.gate_norm == "sigmoid_norm":
            sig = torch.sigmoid(top_v)
            gates = sig / sig.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        else:
            raise ValueError(f"gate_norm '{self.gate_norm}' not supported by product_key")
        if self.capture_aux:
            # For the stage-5 balance/z losses and telemetry: full sub-space scores,
            # the candidate logits (off-candidate probability treated as zero — a
            # documented bias, brief §4), and the selection.
            self.last_aux = {
                "s1": s1,
                "s2": s2,
                "candidates": cand,
                "cand_i1": i1,
                "cand_i2": i2,
                "selected_scores": top_v,
                "selected_idx": idx,
            }
        return idx, gates


@torch.no_grad()
def kmeans_(points: torch.Tensor, k: int, iters: int = 25, seed: int = 0) -> torch.Tensor:
    """Plain k-means on-device (matmul + argmin + index_add; no linalg). [N, d] -> [k, d]."""
    n = points.shape[0]
    if n < k:
        raise ValueError(f"k-means needs at least k={k} points, got {n}")
    torch.manual_seed(seed)
    if points.device.type == "mps":
        torch.mps.manual_seed(seed)
    # Farthest-point init: deterministic given the seeded first pick, and robust to
    # the split-cluster local optima that plain random init falls into.
    first = int(torch.randint(n, (1,), device=points.device).item())
    picks = [points[first]]
    d2min = torch.full((n,), torch.inf, device=points.device, dtype=points.dtype)
    for _ in range(k - 1):
        d2 = (points - picks[-1]).pow(2).sum(-1)
        d2min = torch.minimum(d2min, d2)
        picks.append(points[int(d2min.argmax().item())])
    centers = torch.stack(picks)
    for _ in range(iters):
        d2 = (
            points.pow(2).sum(-1, keepdim=True)
            - 2.0 * (points @ centers.T)
            + centers.pow(2).sum(-1)
        )
        assign = d2.argmin(dim=-1)
        counts = torch.bincount(assign, minlength=k).unsqueeze(-1)  # int adds: exact
        # Cluster sums via chunked one-hot GEMM: index_add_ uses float atomics on
        # MPS whose order varies run to run; GEMM accumulation is deterministic.
        sums = torch.zeros_like(centers)
        for lo in range(0, n, 65536):
            chunk = slice(lo, min(lo + 65536, n))
            one_hot = torch.nn.functional.one_hot(assign[chunk], k).to(points.dtype)
            sums = sums + one_hot.T @ points[chunk]
        centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
    return centers


@torch.no_grad()
def kmeans_init_keys_(
    router: ProductKeyRouter, hidden_states: torch.Tensor, iters: int = 25, seed: int = 0
) -> None:
    """Staged-arm key init (plan §4.2), factorized through the product structure:
    2048 clusters of hidden states would ignore the i*n2+j key factorization, so we
    cluster the two sub-query spaces separately — n1 clusters of q1 and n2 of q2 —
    which is the product-key analogue of k-means-initialized keys (DECISIONS #33).
    """
    q = router.w_q(hidden_states.reshape(-1, hidden_states.shape[-1]).float())
    q1, q2 = q.split(router.half, dim=-1)
    router.k1.copy_(kmeans_(q1, router.n1, iters=iters, seed=seed))
    router.k2.copy_(kmeans_(q2, router.n2, iters=iters, seed=seed + 1))


def router_factory_from_config(cfg: CambiaConfig):
    """The (layer_idx, d_model, device) -> router factory used by cambiafy.

    Deterministic per (run seed, layer): parameters are constructed under a seeded
    RNG. Staged k-means init + freeze scheduling happen in the trainer (stage 7);
    the factory returns the same ProductKeyRouter class for both variants.
    """
    rc, mc = cfg.router, cfg.model

    def factory(layer_idx: int, d_model: int, device: Any) -> nn.Module:
        if rc.variant == "none":
            return DenseRouter()
        if rc.variant == "hash":
            return HashRouter(mc.num_experts, mc.top_k, seed=cfg.run.seed * 1009 + layer_idx)
        if rc.variant in {"product_key", "staged"}:
            if rc.shared_query_proj:
                raise NotImplementedError(
                    "shared W_q is a stubbed config option (brief §4); pin before use"
                )
            torch.manual_seed(cfg.run.seed * 10007 + layer_idx)
            if str(device).startswith("mps"):
                torch.mps.manual_seed(cfg.run.seed * 10007 + layer_idx)
            return ProductKeyRouter(
                d_model,
                mc.num_experts,
                mc.top_k,
                sub_keys=tuple(rc.sub_keys),
                query_dim=rc.query_dim,
                candidate_top_k=rc.candidate_top_k,
                query_batchnorm=rc.query_batchnorm,
                gate_norm=rc.gate_norm,
                device=device,
            )
        raise ValueError(f"unknown router variant '{rc.variant}'")

    return factory
