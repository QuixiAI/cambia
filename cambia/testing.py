"""Test-only references and guards. Never imported by the training path.

This module is the ONLY place a per-expert [d_f, d] matrix may be materialized
(brief §1.3). It holds:

- `materialized_forward`: the W_e = W + U A_e V^T per-expert MoE, built explicitly —
  anchor 1's exact-algebra witness and anchor 3's tolerance target.
- `loop_reference_forward`: the per-token python-loop schedule performing the same
  primitive ops as CambiaMLP.corrected_forward — anchor 2's bitwise reference.
- `exact_mm`: matmul as broadcast-multiply + sum. Integer arithmetic is exact for any
  summation order, and MPS lacks integer GEMM — this sidesteps op support entirely
  while keeping anchor 1 on-device (amendment 1 §3.1).
- `kahan_mm`: fp32 compensated-summation matmul — the precision referee that fp64
  used to be (amendment 1 §3.3), for adjudicating anchor-3 tolerance calls.
- `NoMaterializationGuard`: a TorchDispatchMode that fails the moment any op ALLOCATES
  a tensor with trailing shape [d_f, d] or [d, d_f] (views of frozen weights are
  fine; fresh per-expert matrices are not).
"""

from __future__ import annotations

import contextlib
from typing import Any

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten


def exact_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b via broadcast-multiply + sum: [..., m, k] x [..., k, n] -> [..., m, n]."""
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(dim=-2)


def kahan_sum(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Compensated (Kahan) summation along `dim`, sequential in that dim."""
    x = x.movedim(dim, 0)
    total = torch.zeros_like(x[0])
    comp = torch.zeros_like(x[0])
    for i in range(x.shape[0]):
        y = x[i] - comp
        t = total + y
        comp = (t - total) - y
        total = t
    return total


def kahan_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b with Kahan-compensated reduction over the contraction dim."""
    return kahan_sum(a.unsqueeze(-1) * b.unsqueeze(-3), dim=-2)


def materialized_forward(
    mlp: nn.Module,
    adapter: nn.Module,
    x: torch.Tensor,
    idx: torch.Tensor,
    gates: torch.Tensor,
    mm: Any = exact_mm,
    act: Any = None,
) -> torch.Tensor:
    """The fully materialized per-expert MoE: y = sum_k g_k (W_d + U_d A V_d^T)(h_k),
    h_k = act((W_g + U_g A V_g^T) x) * ((W_u + U_u A V_u^T) x).

    Loops tokens and experts; builds every W_e explicitly. Tiny inputs only.
    `mm` picks the matmul primitive (exact_mm for integer anchors, kahan_mm for the
    referee, torch.matmul for plain fp). `act=None` means identity (anchor 1 tests
    the algebra, which is linear — amendment 1 §3.1).
    """
    w_g, w_u, w_d = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
    ad = adapter
    flat_x = x.reshape(-1, x.shape[-1])
    flat_idx = idx.reshape(-1, idx.shape[-1])
    flat_g = gates.reshape(-1, gates.shape[-1])
    outs = []
    for t in range(flat_x.shape[0]):
        xt = flat_x[t].unsqueeze(-1)  # [d, 1]
        yt = None
        for k in range(flat_idx.shape[-1]):
            e = int(flat_idx[t, k])
            # The only sanctioned materialization of per-expert weights:
            w_g_e = w_g + mm(mm(ad.U_g, ad.A[e, 0]), ad.V_g.T)
            w_u_e = w_u + mm(mm(ad.U_u, ad.A[e, 1]), ad.V_u.T)
            w_d_e = w_d + mm(mm(ad.U_d, ad.A[e, 2]), ad.V_d.T)
            z_g = mm(w_g_e, xt)
            z_u = mm(w_u_e, xt)
            h = (act(z_g) if act is not None else z_g) * z_u
            yk = flat_g[t, k] * mm(w_d_e, h)
            yt = yk if yt is None else yt + yk
        outs.append(yt.squeeze(-1))
    return torch.stack(outs).reshape(*x.shape[:-1], -1)


def loop_reference_forward(
    mlp: nn.Module,
    adapter: nn.Module,
    x: torch.Tensor,
    idx: torch.Tensor,
    gates: torch.Tensor,
) -> torch.Tensor:
    """Per-token loop performing the SAME primitive ops in the SAME order as
    CambiaMLP.corrected_forward — anchor 2's schedule-equivalence reference.

    The frozen trunk GEMMs (gate/up projections; the final down projection and
    U_d read) are SHARED calls with the production path: they sit outside the
    expert loop in both schedules, so they are schedule-invariant by construction,
    and MPS GEMM tiling differs by batch-M, so a row-wise recomputation cannot be
    bit-matched (measured 4.8e-7 on fp32; DECISIONS #31). Everything the collapse
    actually reorders — thin reads, gathered r x r mixes, the per-expert GeGLU, the
    gated k-accumulation — is recomputed per token with 1-D ops, all of which are
    measured bitwise-stable against their batched forms.
    """
    from cambia.modeling_cambia import pairwise_drain, pairwise_push

    ad = adapter
    z_g_all = mlp.gate_proj(x)  # shared with production (schedule-invariant)
    z_u_all = mlp.up_proj(x)
    d_ff = z_g_all.shape[-1]
    flat_x = x.reshape(-1, x.shape[-1])
    flat_zg = z_g_all.reshape(-1, d_ff)
    flat_zu = z_u_all.reshape(-1, d_ff)
    flat_idx = idx.reshape(-1, idx.shape[-1])
    flat_g = gates.float().reshape(-1, gates.shape[-1])  # mirrors production (#33)
    u_g_t, u_u_t = ad.U_g.T.contiguous(), ad.U_u.T.contiguous()
    hbars, cs = [], []
    for t in range(flat_x.shape[0]):
        xt = flat_x[t]  # [d]
        z_g, z_u = flat_zg[t], flat_zu[t]
        t_g = xt @ ad.V_g
        t_u = xt @ ad.V_u
        hbar_slots: list = []  # same pairwise-tree order as production
        c_slots: list = []
        for k in range(flat_idx.shape[-1]):
            e = int(flat_idx[t, k])
            dg = (ad.A[e, 0] @ t_g.unsqueeze(-1)).squeeze(-1) @ u_g_t
            du = (ad.A[e, 1] @ t_u.unsqueeze(-1)).squeeze(-1) @ u_u_t
            h = mlp.act_fn(z_g + dg) * (z_u + du)
            t_d = h @ ad.V_d
            c_k = (ad.A[e, 2] @ t_d.unsqueeze(-1)).squeeze(-1)
            g_k = flat_g[t, k].unsqueeze(-1)
            pairwise_push(hbar_slots, g_k * h)
            pairwise_push(c_slots, g_k * c_k)
        hbars.append(pairwise_drain(hbar_slots).to(x.dtype))
        cs.append(pairwise_drain(c_slots).to(x.dtype))
    hbar_all = torch.stack(hbars).reshape(*x.shape[:-1], d_ff)
    c_all = torch.stack(cs).reshape(*x.shape[:-1], -1)
    return mlp.down_proj(hbar_all) + c_all @ ad.U_d.T.contiguous()  # shared op


class MaterializationError(RuntimeError):
    pass


class NoMaterializationGuard(TorchDispatchMode):
    """Fails if any aten op allocates a tensor with trailing shape [d_f, d] or
    [d, d_f] — the signature of a materialized per-expert weight (brief §1.3).

    View ops (weight transposes inside F.linear) share storage and are exempt; only
    fresh allocations trip the guard.
    """

    def __init__(self, d_model: int, d_ffs: list[int]):
        super().__init__()
        self.forbidden = set()
        for d_ff in d_ffs:
            self.forbidden.add((d_ff, d_model))
            self.forbidden.add((d_model, d_ff))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        input_ptrs = {
            t.untyped_storage().data_ptr()
            for t in tree_flatten((args, kwargs))[0]
            if isinstance(t, torch.Tensor)
        }
        for t in tree_flatten(out)[0]:
            if not isinstance(t, torch.Tensor) or t.dim() < 2:
                continue
            if tuple(t.shape[-2:]) in self.forbidden:
                if t.untyped_storage().data_ptr() in input_ptrs:
                    continue  # a view of an existing tensor (e.g. frozen weight .T)
                raise MaterializationError(
                    f"op {func} allocated a per-expert-shaped tensor {tuple(t.shape)} "
                    f"(brief §1.3: the collapse must never materialize U A V^T)"
                )
        return out


@contextlib.contextmanager
def no_materialization(d_model: int, d_ffs: list[int]):
    with NoMaterializationGuard(d_model, d_ffs):
        yield
