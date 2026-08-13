"""Anchor 4 (CI form) + wrap-level contracts on a tiny random Gemma-4, all on mps:
zero-A identity through the real transformers classes, freeze audit == estimator,
delta round-trip, and the already-cambiafied refusal.

The tiny config mirrors the real E2B structure where it matters (DECISIONS #29/#30):
double-wide MLP on the KV-shared tail layers, mixed sliding/full attention with
shared-KV donors, per-layer input (PLE) machinery.
"""

import pytest
import torch

from cambia.config import CambiaConfig, estimated_trainable_params
from cambia.modeling_cambia import cambiafy, load_delta, save_delta, trainable_state_dict
from cambia.router import HashRouter
from cambia.trunk import freeze_audit
from tests.conftest import requires_mps

E_TINY, K_TINY, R_TINY = 16, 8, 4  # k=8: exercises the pairwise tree (DECISIONS #32)


def _tiny_gemma(device):
    from transformers.models.gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    cfg = Gemma4TextConfig(
        hidden_size=32,
        num_hidden_layers=4,
        intermediate_size=48,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=160,
        use_double_wide_mlp=True,
        num_kv_shared_layers=2,
        layer_types=["sliding_attention", "full_attention"] * 2,
        sliding_window=8,
        hidden_size_per_layer_input=8,
        max_position_embeddings=128,
        final_logit_softcapping=30.0,  # mirrors the real checkpoint
    )
    torch.manual_seed(0)
    model = Gemma4ForCausalLM(cfg)
    # Random-init embeddings give the tied lm_head row norms ~0.11; with the frozen
    # final RMSNorm bounding |h| at ~sqrt(d), achievable logit separation would be
    # capped at ~0.6 nats and nothing could overfit (anchor-5 finding). The real
    # E2B has trained embedding norms; scale the tied table to match that regime.
    with torch.no_grad():
        model.model.embed_tokens.weight.mul_(40.0)
    return model.to(device).eval()


def _tiny_cambia_cfg() -> CambiaConfig:
    return CambiaConfig.from_dict(
        {
            "run": {"run_name": "tiny-wrap-test", "device": "mps"},
            "model": {
                "d_model": 32,
                "n_layers": 4,
                "d_ff": 48,
                "n_wide_layers": 2,
                "num_experts": E_TINY,
                "top_k": K_TINY,
                "rank": R_TINY,
                "adapter_init": "pissa",
            },
            "router": {"variant": "hash", "gate_norm": "uniform"},
            "losses": {"alpha_lb": 0.0, "alpha_z": 0.0},
        }
    )


def _wrap(model, cfg):
    return cambiafy(model, cfg, router_factory=lambda i, d, dev: HashRouter(E_TINY, K_TINY, seed=i))


@requires_mps
def test_anchor4_zero_a_identity_tiny():
    """Anchor 4: full pipeline at init vs the unwrapped trunk — corrections exactly
    zero, logits identical. Uniform 1/k gates with k a power of two make the gated
    accumulation exact, so this asserts bitwise equality, stronger than allclose."""
    device = torch.device("mps")
    model = _tiny_gemma(device)
    ids = torch.randint(0, 160, (2, 12), device=device, generator=None)
    with torch.no_grad():
        baseline = model(ids).logits.clone()
    wrapped = _wrap(model, _tiny_cambia_cfg())
    for w in wrapped:
        w.capture_stats = True
    with torch.no_grad():
        cambia_logits = model(ids).logits
    for i, w in enumerate(wrapped):
        assert w.last_stats == {"dg": 0.0, "du": 0.0, "c": 0.0}, (
            f"layer {i}: nonzero correction at zero-A: {w.last_stats}"
        )
    assert torch.equal(cambia_logits, baseline), (
        f"zero-A logits differ: max|d|={(cambia_logits - baseline).abs().max().item():.3e}"
    )


@requires_mps
def test_freeze_audit_matches_estimator():
    """The exact live trainable count equals the config-derived estimate
    (amendment 1 §1: audit reports live counts; estimator is the expectation)."""
    device = torch.device("mps")
    model = _tiny_gemma(device)
    cfg = _tiny_cambia_cfg()
    _wrap(model, cfg)
    expected = estimated_trainable_params(cfg)["total"]
    assert estimated_trainable_params(cfg)["router"] == 0  # hash: no router params
    audit = freeze_audit(model, expect_trainable=expected)
    assert audit["trainable_params"] == expected


@requires_mps
def test_delta_round_trip(tmp_path):
    """save_pretrained-style delta round-trip: save -> fresh wrap -> load ->
    identical logits (brief §5 addition)."""
    device = torch.device("mps")
    cfg = _tiny_cambia_cfg()
    model = _tiny_gemma(device)
    wrapped = _wrap(model, cfg)
    # Make the delta nontrivial: nudge every trainable tensor deterministically.
    with torch.no_grad():
        for _i, w in enumerate(wrapped):
            for _j, p in enumerate(w.adapter.parameters()):
                p.add_(torch.linspace(-0.05, 0.05, p.numel(), device=device).view(p.shape))
    ids = torch.arange(24, device=device).reshape(2, 12) % 160
    with torch.no_grad():
        want = model(ids).logits.clone()
    path = tmp_path / "delta.safetensors"
    save_delta(model, path)

    model2 = _tiny_gemma(device)
    _wrap(model2, cfg)
    load_delta(model2, path)
    with torch.no_grad():
        got = model2(ids).logits
    assert torch.equal(got, want)
    assert set(trainable_state_dict(model2)) == set(trainable_state_dict(model))


@requires_mps
def test_double_wrap_refused():
    device = torch.device("mps")
    model = _tiny_gemma(device)
    cfg = _tiny_cambia_cfg()
    _wrap(model, cfg)
    with pytest.raises(ValueError, match="already cambiafied"):
        _wrap(model, cfg)


def _tiny_pk_cfg() -> CambiaConfig:
    return CambiaConfig.from_dict(
        {
            "run": {"run_name": "tiny-pk-wrap-test", "device": "mps"},
            "model": {
                "d_model": 32,
                "n_layers": 4,
                "d_ff": 48,
                "n_wide_layers": 2,
                "num_experts": E_TINY,
                "top_k": K_TINY,
                "rank": R_TINY,
                "adapter_init": "pissa",
            },
            "router": {
                "variant": "product_key",
                "query_dim": 8,
                "sub_keys": [4, 4],
                "candidate_top_k": 4,  # c*c = 16 >= top_k = 8; c >= sqrt coverage
            },
        }
    )


@requires_mps
def test_anchor4_zero_a_identity_product_key():
    """Anchor 4, softmax-gates form: gates sum to 1 only within fp32 ulp, so the
    identity is allclose at the brief's tolerance (fp32 atol <= 1e-5), while the
    correction tensors are still exactly zero. On the bf16 real trunk the fp32
    lane accumulation makes this bitwise — the local gate asserts that."""
    from cambia.router import router_factory_from_config

    device = torch.device("mps")
    model = _tiny_gemma(device)
    cfg = _tiny_pk_cfg()
    ids = torch.randint(0, 160, (2, 12), device=device)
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
    assert max_d <= 1e-5, f"zero-A (softmax gates) identity: max|dlogit|={max_d:.3e}"


@requires_mps
def test_freeze_audit_counts_product_key_router():
    from cambia.router import router_factory_from_config

    device = torch.device("mps")
    model = _tiny_gemma(device)
    cfg = _tiny_pk_cfg()
    cambiafy(model, cfg, router_factory=router_factory_from_config(cfg))
    parts = estimated_trainable_params(cfg)
    # router estimate: per layer W_q (8*32) + keys (4+4)*(8//2) = 256 + 32 = 288
    assert parts["router"] == 4 * (8 * 32 + (4 + 4) * 4)
    audit = freeze_audit(model, expect_trainable=parts["total"])
    assert audit["trainable_params"] == parts["total"]
