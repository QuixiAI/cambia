"""Cambia model: frozen Gemma-4 trunk + routed rank-r corrections (stage 3).

The collapsed forward (brief §3) wraps each LM layer's Gemma4TextMLP — wrap, never
fork (brief §1.2). Per token: thin reads t = x @ V, gathered r x r cores A[idx] over
the selected top-k experts, the per-expert GeGLU nonlinearity, gated accumulation, and
the collapsed down path down(hbar) + c @ U_d^T. The per-expert [d_f, d] matrix
U @ A_e @ V^T is NEVER materialized here — only cambia/testing.py may do that, and a
TorchDispatchMode guard enforces it in CI (brief §1.3).

Schedule note: the k-loop (k = top_k, fixed and small) is the production schedule —
vectorized over batch and tokens, sequentially accumulating over the k experts. This
avoids the [B, T, k, d_f] hot spot entirely and makes the per-k op order explicit,
which is what anchor 2 (bitwise schedule equivalence, amendment 1 §3) verifies against
the per-token loop reference.

Per-layer widths differ (DECISIONS #30: double-wide MLP on layers 15-34), so every
shape here is read from the live frozen weights, never from global config.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from cambia.config import CambiaConfig

__all__ = [
    "CambiaAdapter",
    "CambiaMLP",
    "apply_kernel_backend",
    "cambiafy",
    "find_lm_layers",
    "load_delta",
    "pissa_init_",
    "save_delta",
    "trainable_state_dict",
]


class CambiaAdapter(nn.Module):
    """Trainable state for one layer: shared bases U/V per FFN matrix + the A-table.

    A is stored [E, 3, r, r] per layer (matrix order: 0=gate, 1=up, 2=down) — one
    contiguous parameter per layer so the optimizer sees one tensor and gathers hit
    one storage. Zero-init A => the layer is exactly the frozen trunk at step 0.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int,
        rank: int,
        device: Any = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.d_model, self.d_ff, self.num_experts, self.rank = d_model, d_ff, num_experts, rank
        self.V_g = nn.Parameter(torch.zeros(d_model, rank, **kw))
        self.V_u = nn.Parameter(torch.zeros(d_model, rank, **kw))
        self.U_g = nn.Parameter(torch.zeros(d_ff, rank, **kw))
        self.U_u = nn.Parameter(torch.zeros(d_ff, rank, **kw))
        self.V_d = nn.Parameter(torch.zeros(d_ff, rank, **kw))
        self.U_d = nn.Parameter(torch.zeros(d_model, rank, **kw))
        self.A = nn.Parameter(torch.zeros(num_experts, 3, rank, rank, **kw))


def _ns_orthonormalize(y: torch.Tensor, steps: int = 10) -> torch.Tensor:
    """Newton-Schulz column orthonormalization — pure matmuls, MPS-native."""
    y = y / y.norm().clamp_min(1e-12)  # Frobenius >= spectral: puts sigma in (0, 1]
    for _ in range(steps):
        y = 1.5 * y - 0.5 * y @ (y.T @ y)
    return y


@torch.no_grad()
def pissa_init_(adapter: CambiaAdapter, mlp: nn.Module, seed: int = 0, niter: int = 8) -> None:
    """PiSSA-style init: orthonormal bases of the top-r left/right singular subspaces
    of each frozen matrix, computed on the weights' own device.

    torch.linalg.svd is NOT implemented on MPS (torch silently falls back to CPU —
    the exact detour the platform contract bans), so this uses subspace iteration
    with Newton-Schulz orthonormalization: matmuls only, MPS-native, deterministic
    under the seeded device RNG. A basis of the top-r subspace is functionally
    equivalent to the singular vectors themselves for this architecture — U A V^T is
    invariant to in-subspace rotations, which A absorbs (DECISIONS #31). No
    singular-value scaling: the scale is A's to learn.
    """
    torch.manual_seed(seed)
    if adapter.V_g.device.type == "mps":
        torch.mps.manual_seed(seed)
    r = adapter.rank
    for weight, u_name, v_name in [
        (mlp.gate_proj.weight, "U_g", "V_g"),
        (mlp.up_proj.weight, "U_u", "V_u"),
        (mlp.down_proj.weight, "U_d", "V_d"),
    ]:
        w = weight.detach().float()
        v = torch.randn(w.shape[1], r, device=w.device, dtype=w.dtype)
        v = _ns_orthonormalize(v)
        for _ in range(niter):
            v = _ns_orthonormalize(w.T @ (w @ v))
        u = _ns_orthonormalize(w @ v)
        getattr(adapter, u_name).copy_(u)
        getattr(adapter, v_name).copy_(v)


def pairwise_push(slots: list, val: torch.Tensor) -> None:
    """Streaming pairwise (tree) accumulation, binary-counter style.

    Sequential partial sums of the k gate-weighted lanes hit non-power-of-two
    multiples (3h/8, 5h/8, ...) that ROUND in bf16 — measured 3e-2 per layer at
    zero-A, compounding to ~9 in the logits (DECISIONS #32). The tree keeps every
    combine a sum of equal-provenance terms: exact for identical lanes at any
    power-of-two k (the zero-A identity), and better-conditioned for real gates.
    Holds at most ceil(log2 k)+1 lane tensors.
    """
    level = 0
    while level < len(slots) and slots[level] is not None:
        val = slots[level] + val
        slots[level] = None
        level += 1
    if level == len(slots):
        slots.append(val)
    else:
        slots[level] = val


def pairwise_drain(slots: list) -> torch.Tensor:
    """Combine remaining tree levels, ascending — deterministic for any k."""
    total = None
    for s in slots:
        if s is not None:
            total = s if total is None else total + s
    return total


class CambiaMLP(nn.Module):
    """Frozen Gemma4TextMLP + CambiaAdapter + router, executing the collapsed schedule."""

    def __init__(self, mlp: nn.Module, adapter: CambiaAdapter, router: nn.Module):
        super().__init__()
        self.mlp = mlp  # frozen trunk module, untouched
        self.adapter = adapter
        self.router = router
        self.capture_stats = False
        self.last_stats: dict[str, float] | None = None
        self.capture_routing = False
        self.last_routing: tuple[torch.Tensor, torch.Tensor] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idx, gates = self.router(x)
        if self.capture_routing:
            self.last_routing = (idx.detach(), gates.detach())
        return self.corrected_forward(x, idx, gates)

    def corrected_forward(
        self, x: torch.Tensor, idx: torch.Tensor, gates: torch.Tensor
    ) -> torch.Tensor:
        """The collapsed schedule (brief §3), k-loop form.

        x [..., d]; idx [..., k] int64 expert ids; gates [..., k] mixing weights.
        """
        mlp, ad = self.mlp, self.adapter
        dtype = x.dtype
        # Router-dtype invariant (DECISIONS #33): gates fp32, lane accumulation in
        # fp32 via type promotion, ONE cast back after the drain. Softmax gates sum
        # to 1 within fp32 ulp (~1e-7), far inside bf16 spacing, so the cast-back
        # keeps the zero-A identity bitwise even on a bf16 trunk.
        gates = gates.float()
        z_g = mlp.gate_proj(x)  # [..., d_f]   frozen
        z_u = mlp.up_proj(x)  # [..., d_f]   frozen
        t_g = x @ ad.V_g.to(dtype)  # [..., r]     thin reads, once per token
        t_u = x @ ad.V_u.to(dtype)
        # .contiguous(): a transpose-VIEW operand hits a transB GEMM whose reduction
        # order differs between the vector and batch paths on MPS (anchor 2 finding,
        # DECISIONS #31); contiguous operands are bitwise schedule-stable.
        u_g_t = ad.U_g.to(dtype).T.contiguous()
        u_u_t = ad.U_u.to(dtype).T.contiguous()
        v_d = ad.V_d.to(dtype)
        # Cast the WHOLE A-table once per forward, then gather from the cast copy:
        # cast commutes with gather elementwise (bitwise-identical results), and it
        # replaces 3k per-loop gather-output casts (~25MB/layer at T=4096) with one
        # 6MB kernel. Grads still flow to the fp32 master through the cast.
        a_cast = ad.A.to(dtype)
        stats = {"dg": 0.0, "du": 0.0, "c": 0.0} if self.capture_stats else None

        hbar_slots: list = []  # pairwise-tree accumulation of gated GeGLU lanes
        c_slots: list = []  # and of the collapsed down-path reads, [..., r]
        for k in range(idx.shape[-1]):
            e = idx[..., k]  # [...]
            a_g = a_cast[e, 0]  # [..., r, r]  gather from the pre-cast table
            a_u = a_cast[e, 1]
            a_d = a_cast[e, 2]
            dg = (a_g @ t_g.unsqueeze(-1)).squeeze(-1) @ u_g_t  # [..., d_f]
            du = (a_u @ t_u.unsqueeze(-1)).squeeze(-1) @ u_u_t
            h = mlp.act_fn(z_g + dg) * (z_u + du)  # per-expert nonlinearity
            t_d = h @ v_d  # [..., r]
            c_k = (a_d @ t_d.unsqueeze(-1)).squeeze(-1)  # [..., r]
            g_k = gates[..., k].unsqueeze(-1)
            pairwise_push(hbar_slots, g_k * h)
            pairwise_push(c_slots, g_k * c_k)
            if stats is not None:
                stats["dg"] = max(stats["dg"], dg.abs().max().item())
                stats["du"] = max(stats["du"], du.abs().max().item())
        hbar = pairwise_drain(hbar_slots).to(dtype)
        c = pairwise_drain(c_slots).to(dtype)
        y = mlp.down_proj(hbar) + c @ ad.U_d.to(dtype).T.contiguous()
        if stats is not None:
            stats["c"] = c.abs().max().item()
            self.last_stats = stats
        return y


def apply_kernel_backend(wrapped: list[CambiaMLP], backend: str) -> None:
    """Flip wrapped layers onto an accelerated backend. "reference" is a no-op.

    "compile": torch.compile over corrected_forward only. Measured 3.6x on the
    layer / 1.52x end-to-end forward, but REJECTED by the parity gate on bf16
    trunks (DECISIONS #39): inductor fuses the lane accumulation into bf16
    (breaking the fp32-lane contract — the #32 failure signature, zero-A maxdiff
    1.94) and dynamo errors inside the checkpointed backward. The machinery stays
    for re-evaluation; no profile enables it.
    """
    if backend == "reference":
        return
    if backend == "compile":
        for w in wrapped:
            w.corrected_forward = torch.compile(w.corrected_forward)
        return
    if backend in {"metal", "hip"}:
        __import__(f"cambia.kernels.{backend}")  # placeholder: raises ImportError
        return
    raise ValueError(f"unknown kernel_backend '{backend}'")


def find_lm_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the LM decoder-layer list on any Gemma-4 wrapper class.

    Picks the longest ModuleList whose members carry a GeGLU mlp — robust to
    ForCausalLM vs ForConditionalGeneration nesting.
    """
    best = None
    for _, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) > 0:
            first = module[0]
            mlp = getattr(first, "mlp", None)
            is_geglu = mlp is not None and hasattr(mlp, "gate_proj") and hasattr(mlp, "down_proj")
            if is_geglu or isinstance(mlp, CambiaMLP):
                if best is None or len(module) > len(best):
                    best = module
    if best is None:
        raise ValueError("no decoder-layer ModuleList with a GeGLU mlp found")
    return best


def cambiafy(
    model: nn.Module,
    cfg: CambiaConfig,
    router_factory: Any,
) -> list[CambiaMLP]:
    """Wrap every LM layer's mlp in a CambiaMLP. Trunk params are frozen first.

    router_factory(layer_idx, d_model, device) -> nn.Module implementing
    x -> (idx [..., k] int64, gates [..., k] fp32). See
    router.router_factory_from_config for the config-driven one.
    """
    from cambia.trunk import freeze_all

    freeze_all(model)
    layers = find_lm_layers(model)
    wrapped: list[CambiaMLP] = []
    for i, layer in enumerate(layers):
        mlp = layer.mlp
        if isinstance(mlp, CambiaMLP):
            raise ValueError(f"layer {i} is already cambiafied")
        d_model = mlp.gate_proj.in_features
        d_ff = mlp.gate_proj.out_features  # per-layer width (DECISIONS #30)
        device = mlp.gate_proj.weight.device
        adapter = CambiaAdapter(d_model, d_ff, cfg.model.num_experts, cfg.model.rank, device=device)
        if cfg.model.adapter_init == "pissa":
            pissa_init_(adapter, mlp, seed=cfg.run.seed + i)
        layer.mlp = CambiaMLP(mlp, adapter, router_factory(i, d_model, device))
        wrapped.append(layer.mlp)
    return wrapped


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Every trainable tensor by qualified name — the delta, nothing else."""
    return {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}


def save_delta(model: nn.Module, path: str | Path) -> None:
    from safetensors.torch import save_file

    state = {k: v.contiguous() for k, v in trainable_state_dict(model).items()}
    save_file(state, str(path))


def load_delta(model: nn.Module, path: str | Path) -> None:
    from safetensors.torch import load_file

    state = load_file(str(path))
    live = {n: p for n, p in model.named_parameters() if p.requires_grad}
    missing = sorted(set(live) - set(state))
    unexpected = sorted(set(state) - set(live))
    if missing or unexpected:
        raise ValueError(f"delta mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    with torch.no_grad():
        for name, param in live.items():
            param.copy_(state[name].to(param.device, param.dtype))
