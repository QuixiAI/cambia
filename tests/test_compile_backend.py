"""kernel_backend="compile" parity gate (DECISIONS #39) — local gate.

The compiled collapsed forward is a backend like any other: eager stays the
oracle; zero-A identity must stay BITWISE; nonzero-A outputs must sit within
bf16-scale tolerance of eager. Runs on the tiny model (compile warmup makes it a
local gate, not CI)."""

import os

import pytest
import torch

from cambia.modeling_cambia import apply_kernel_backend, cambiafy
from cambia.router import router_factory_from_config
from tests.conftest import requires_mps
from tests.test_model_wrap import _tiny_gemma, _tiny_pk_cfg

pytestmark = [
    requires_mps,
    pytest.mark.skipif(
        os.environ.get("RUN_LOCAL_GATES") != "1",
        reason="local gate: compile warmup is slow (RUN_LOCAL_GATES=1)",
    ),
]


@pytest.mark.xfail(
    strict=False,
    reason="REJECTED 2026-08-15 (DECISIONS #39): on bf16 trunks inductor fuses the "
    "lane accumulation into bf16, breaking the fp32-lane contract (real-model zero-A "
    "maxdiff 1.94 — the #32 failure signature), and dynamo errors inside the "
    "checkpointed backward. Re-evaluate with a scoped-compile variant.",
)
def test_compile_backend_parity():
    device = torch.device("mps")
    cfg = _tiny_pk_cfg()
    model = _tiny_gemma(device).to(torch.bfloat16)  # reproduce the real failure mode
    wrapped = cambiafy(model, cfg, router_factory=router_factory_from_config(cfg))
    ids = torch.randint(0, 160, (2, 12), device=device)

    with torch.no_grad():
        eager_zero = model(ids).logits.clone()
        for i, w in enumerate(wrapped):
            torch.manual_seed(i)
            torch.mps.manual_seed(i)
            w.adapter.A.add_(torch.randn_like(w.adapter.A) * 1e-3)
        eager_pert = model(ids).logits.clone()
        for w in wrapped:
            w.adapter.A.zero_()

    apply_kernel_backend(wrapped, "compile")
    with torch.no_grad():
        comp_zero = model(ids).logits
    assert torch.equal(comp_zero, eager_zero), (
        f"compile broke zero-A identity: {(comp_zero - eager_zero).abs().max().item():.3e}"
    )
    with torch.no_grad():
        for i, w in enumerate(wrapped):
            torch.manual_seed(i)
            torch.mps.manual_seed(i)
            w.adapter.A.add_(torch.randn_like(w.adapter.A) * 1e-3)
        comp_pert = model(ids).logits
    rel = ((comp_pert - eager_pert).abs().max() / eager_pert.abs().max().clamp_min(1e-6)).item()
    assert rel < 3e-2, f"compile parity beyond bf16 tolerance: rel={rel:.3e}"
