"""Verification anchors 1-3 + the no-materialization guard (brief §5, amendment 1 §3).

All on the mps device. Anchor 1: int64 exact equality (integer GPU arithmetic is
exact — stronger than the fp64 version it replaces). Anchor 2: fp32 bitwise schedule
equivalence. Anchor 3: materialized-path relative error in fp32/bf16, with the
Kahan-summed fp32 reference as referee.
"""

import pytest
import torch
from torch import nn

from cambia.modeling_cambia import CambiaAdapter, CambiaMLP
from cambia.testing import (
    MaterializationError,
    exact_mm,
    kahan_mm,
    loop_reference_forward,
    materialized_forward,
    no_materialization,
)
from tests.conftest import requires_mps

# Tiny geometry (brief §5.1): d=6, d_f=8, r=2, E=4, k=2, N tokens.
D, D_F, R, E, K = 6, 8, 2, 4, 2


class TinyMLP(nn.Module):
    """Gemma4TextMLP-shaped module (gate/up/down + act_fn) for anchor tests."""

    def __init__(self, d, d_f, device, dtype, act=None):
        super().__init__()
        self.gate_proj = nn.Linear(d, d_f, bias=False, device=device, dtype=dtype)
        self.up_proj = nn.Linear(d, d_f, bias=False, device=device, dtype=dtype)
        self.down_proj = nn.Linear(d_f, d, bias=False, device=device, dtype=dtype)
        self.act_fn = act if act is not None else nn.GELU(approximate="tanh")


def _int_setup(device, lo=-3, hi=4):
    """Small-integer weights/adapter/inputs as int64 mps tensors (magnitudes keep
    every intermediate far below 2^63). Deterministic arange-based mixing — created
    directly on mps, no CPU RNG (the mps_guard enforces this)."""
    state = {"salt": 0}

    def ints(*shape):
        n = 1
        for s in shape:
            n *= s
        state["salt"] += 1
        seq = torch.arange(n, device=device, dtype=torch.int64)
        vals = (seq * 1103515245 + state["salt"] * 12345) % (hi - lo) + lo
        return vals.reshape(shape)

    class Holder:
        pass

    mlp = Holder()
    mlp.gate_proj = Holder()
    mlp.up_proj = Holder()
    mlp.down_proj = Holder()
    mlp.gate_proj.weight = ints(D_F, D)
    mlp.up_proj.weight = ints(D_F, D)
    mlp.down_proj.weight = ints(D, D_F)
    ad = Holder()
    ad.U_g, ad.U_u = ints(D_F, R), ints(D_F, R)
    ad.V_g, ad.V_u = ints(D, R), ints(D, R)
    ad.V_d, ad.U_d = ints(D_F, R), ints(D, R)
    ad.A = ints(E, 3, R, R)
    n_tokens = 5
    x = ints(n_tokens, D)
    idx = ints(n_tokens, K).abs() % E
    gates = ints(n_tokens, K)  # integer gates: the identity is linear in g
    return mlp, ad, x, idx, gates


def _collapsed_int_forward(mlp, ad, x, idx, gates):
    """The collapsed schedule with exact_mm primitives, identity activation —
    mirrors CambiaMLP.corrected_forward op-for-op in integer arithmetic."""
    z_g = exact_mm(x, mlp.gate_proj.weight.T)
    z_u = exact_mm(x, mlp.up_proj.weight.T)
    t_g = exact_mm(x, ad.V_g)
    t_u = exact_mm(x, ad.V_u)
    hbar = None
    c = None
    for k in range(idx.shape[-1]):
        e = idx[:, k]
        dg = exact_mm(exact_mm(ad.A[e, 0], t_g.unsqueeze(-1)).squeeze(-1), ad.U_g.T)
        du = exact_mm(exact_mm(ad.A[e, 1], t_u.unsqueeze(-1)).squeeze(-1), ad.U_u.T)
        h = (z_g + dg) * (z_u + du)  # identity activation: the algebra is linear
        t_d = exact_mm(h, ad.V_d)
        c_k = exact_mm(ad.A[e, 2], t_d.unsqueeze(-1)).squeeze(-1)
        g_k = gates[:, k].unsqueeze(-1)
        hbar = g_k * h if hbar is None else hbar + g_k * h
        c = g_k * c_k if c is None else c + g_k * c_k
    return exact_mm(hbar, mlp.down_proj.weight.T) + exact_mm(c, ad.U_d.T)


@requires_mps
def test_anchor1_exact_algebra_int64(mps_guard):
    """Anchor 1: collapsed schedule == fully materialized per-expert MoE, EXACTLY,
    in int64 on mps. Equality, not closeness."""
    device = mps_guard
    mlp, ad, x, idx, gates = _int_setup(device)
    collapsed = _collapsed_int_forward(mlp, ad, x, idx, gates)
    materialized = materialized_forward(mlp, ad, x, idx, gates, mm=exact_mm, act=None)
    assert collapsed.dtype == torch.int64 and collapsed.device.type == "mps"
    assert torch.equal(collapsed, materialized)


def _fp_setup(device, dtype, n_tokens=10, seed=11, k=K):
    # n_tokens chosen so no flattened batch dim collides with D or D_F — the
    # materialization guard matches trailing shapes, and (B*T, d) == (d_f, d) at
    # d_f=8, B*T=8 would false-positive. Real dims dodge this by construction.
    torch.manual_seed(seed)
    if device.type == "mps":
        torch.mps.manual_seed(seed)
    mlp = TinyMLP(D, D_F, device, dtype)
    ad = CambiaAdapter(D, D_F, E, R, device=device, dtype=dtype)
    with torch.no_grad():
        for p in ad.parameters():
            p.copy_(torch.randn_like(p) * 0.5)
    x = torch.randn(2, n_tokens // 2, D, device=device, dtype=dtype)
    idx = torch.randint(0, E, (2, n_tokens // 2, k), device=device)
    gates = torch.softmax(torch.randn(2, n_tokens // 2, k, device=device, dtype=dtype), dim=-1)
    return mlp, ad, x, idx, gates


@requires_mps
@pytest.mark.parametrize("k", [2, 4, 8], ids=lambda k: f"k{k}")
def test_anchor2_schedule_equivalence_bitwise_fp32(mps_guard, k):
    """Anchor 2: vectorized collapsed forward vs per-token loop reference —
    bit-identical in fp32 on mps. k spans the pairwise-tree accumulation depths
    (k=8 is the production top_k; sequential accumulation is what k=2 masked)."""
    device = mps_guard
    mlp, ad, x, idx, gates = _fp_setup(device, torch.float32, k=k)
    cambia = CambiaMLP(mlp, ad, router=None)
    vectorized = cambia.corrected_forward(x, idx, gates)
    looped = loop_reference_forward(mlp, ad, x, idx, gates)
    assert torch.equal(vectorized, looped), (
        f"bitwise mismatch: max|diff|={(vectorized - looped).abs().max().item():.3e}"
    )


@requires_mps
@pytest.mark.parametrize(
    "dtype,rel_tol",
    [(torch.float32, 3e-6), (torch.bfloat16, 3e-2)],
    ids=["fp32", "bf16"],
)
def test_anchor3_materialized_path_tolerance(mps_guard, dtype, rel_tol):
    """Anchor 3: collapsed vs (W + U A V^T)-materialized on a pinned random batch,
    relative error under the recorded threshold, with the GeGLU nonlinearity live."""
    device = mps_guard
    mlp, ad, x, idx, gates = _fp_setup(device, dtype)
    cambia = CambiaMLP(mlp, ad, router=None)
    collapsed = cambia.corrected_forward(x, idx, gates)
    materialized = materialized_forward(mlp, ad, x, idx, gates, mm=torch.matmul, act=mlp.act_fn)
    scale = materialized.abs().max().clamp_min(1e-6)
    rel = ((collapsed - materialized).abs().max() / scale).item()
    assert rel < rel_tol, f"relative error {rel:.3e} exceeds {rel_tol}"


@requires_mps
def test_anchor3_kahan_referee(mps_guard):
    """The Kahan fp32 reference adjudicates: both the collapsed and the materialized
    path must sit within the same distance band of the compensated-summation result
    (amendment 1 §3.3)."""
    device = mps_guard
    mlp, ad, x, idx, gates = _fp_setup(device, torch.float32)
    cambia = CambiaMLP(mlp, ad, router=None)
    collapsed = cambia.corrected_forward(x, idx, gates)
    materialized = materialized_forward(mlp, ad, x, idx, gates, mm=torch.matmul, act=mlp.act_fn)
    referee = materialized_forward(mlp, ad, x, idx, gates, mm=kahan_mm, act=mlp.act_fn)
    scale = referee.abs().max().clamp_min(1e-6)
    d_collapsed = ((collapsed - referee).abs().max() / scale).item()
    d_materialized = ((materialized - referee).abs().max() / scale).item()
    assert d_collapsed < 3e-6 and d_materialized < 3e-6, (
        f"referee distances: collapsed={d_collapsed:.3e} materialized={d_materialized:.3e}"
    )


@requires_mps
def test_no_materialization_guard(mps_guard):
    """Brief §1.3 regression: the guard stays silent through the collapsed forward
    and trips on the test-only materialized path."""
    device = mps_guard
    mlp, ad, x, idx, gates = _fp_setup(device, torch.float32)
    cambia = CambiaMLP(mlp, ad, router=None)
    with no_materialization(D, [D_F]):
        cambia.corrected_forward(x, idx, gates)  # must not trip
    with pytest.raises(MaterializationError):
        with no_materialization(D, [D_F]):
            materialized_forward(mlp, ad, x, idx, gates, mm=torch.matmul, act=mlp.act_fn)
