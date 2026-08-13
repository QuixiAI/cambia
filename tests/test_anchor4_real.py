"""Anchor 4 against the real pinned checkpoint — the stage-3 LOCAL gate.

Needs the downloaded E2B-it snapshot and ~11 GB of unified memory; runs with
RUN_LOCAL_GATES=1 on the training machine (CI runs the tiny-model form in
test_model_wrap.py). Asserts: corrections exactly zero at zero-A, logits bitwise
equal to the frozen trunk (uniform 1/8 gates make the accumulation exact), and the
live freeze audit equal to the config estimator.
"""

import os
from pathlib import Path

import pytest
import torch

from tests.conftest import requires_mps

pytestmark = [
    requires_mps,
    pytest.mark.skipif(
        os.environ.get("RUN_LOCAL_GATES") != "1",
        reason="local gate: set RUN_LOCAL_GATES=1 on the training machine",
    ),
]

REPO = Path(__file__).resolve().parents[1]

TEXT = (
    "The collapse identity is the whole point: a routed mixture of rank-sixteen "
    "corrections executes as one dense trunk pass plus thin reads, exactly, with "
    "no per-expert weight ever materialized. At zero A the model must be the "
    "frozen trunk to the bit. This paragraph exists to give the tokenizer a few "
    "hundred real tokens of ordinary English prose, including some numbers "
    "(35 layers, 2048 experts, top-8 routing, rank 16) and punctuation; the "
    "logits computed over it before and after wrapping are compared elementwise."
)


def test_anchor4_real_checkpoint_zero_a_identity():
    from cambia.config import CambiaConfig, estimated_trainable_params
    from cambia.modeling_cambia import cambiafy
    from cambia.router import HashRouter
    from cambia.trunk import freeze_audit, load_trunk

    cfg = CambiaConfig.from_yaml(
        REPO / "configs" / "hash_router.yaml",
        profile=REPO / "profiles" / "metal_pilot.yaml",
    )
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.data.tokenizer, revision=cfg.data.tokenizer_revision)
    ids = tok(TEXT, return_tensors="pt").input_ids.to("mps")

    model = load_trunk(cfg, device="mps")
    with torch.no_grad():
        baseline = model(ids).logits.clone()

    wrapped = cambiafy(
        model,
        cfg,
        router_factory=lambda i, d, dev: HashRouter(cfg.model.num_experts, cfg.model.top_k, seed=i),
    )
    assert len(wrapped) == cfg.model.n_layers
    for w in wrapped:
        w.capture_stats = True
    with torch.no_grad():
        logits = model(ids).logits

    for i, w in enumerate(wrapped):
        assert w.last_stats == {"dg": 0.0, "du": 0.0, "c": 0.0}, (
            f"layer {i}: nonzero corrections {w.last_stats}"
        )
    max_d = (logits - baseline).abs().max().item()
    expected = estimated_trainable_params(cfg)["total"]
    audit = freeze_audit(model, expect_trainable=expected)
    print(
        f"\nanchor4[real]: tokens={tuple(ids.shape)} max|dlogit|={max_d:.3e} "
        f"trainable={audit['trainable_params']:,} (estimator {expected:,})"
    )
    assert torch.equal(logits, baseline), f"zero-A identity broken: max|dlogit|={max_d:.3e}"


def test_anchor4_real_checkpoint_product_key_zero_a():
    """Softmax-gates zero-A on the real bf16 trunk: the fp32 gate/lane invariant
    (DECISIONS #33) predicts the cast-back absorbs the fp32 softmax-sum ulp, making
    even this form bitwise. Falsifiable here; the printed max|dlogit| is the record."""
    from transformers import AutoTokenizer

    from cambia.config import CambiaConfig, estimated_trainable_params
    from cambia.modeling_cambia import cambiafy
    from cambia.router import router_factory_from_config
    from cambia.trunk import freeze_audit, load_trunk

    cfg = CambiaConfig.from_yaml(
        REPO / "configs" / "cambia_primary.yaml",
        profile=REPO / "profiles" / "metal_pilot.yaml",
    )
    tok = AutoTokenizer.from_pretrained(cfg.data.tokenizer, revision=cfg.data.tokenizer_revision)
    ids = tok(TEXT, return_tensors="pt").input_ids.to("mps")
    model = load_trunk(cfg, device="mps")
    with torch.no_grad():
        baseline = model(ids).logits.clone()
    wrapped = cambiafy(model, cfg, router_factory=router_factory_from_config(cfg))
    for w in wrapped:
        w.capture_stats = True
    with torch.no_grad():
        logits = model(ids).logits
    for i, w in enumerate(wrapped):
        assert w.last_stats == {"dg": 0.0, "du": 0.0, "c": 0.0}, f"layer {i}: {w.last_stats}"
    max_d = (logits - baseline).abs().max().item()
    expected = estimated_trainable_params(cfg)["total"]
    audit = freeze_audit(model, expect_trainable=expected)
    print(
        f"\nanchor4[real, product-key]: max|dlogit|={max_d:.3e} "
        f"trainable={audit['trainable_params']:,} (estimator {expected:,})"
    )
    assert torch.equal(logits, baseline), f"product-key zero-A: max|dlogit|={max_d:.3e}"
