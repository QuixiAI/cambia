"""Stage-5 loss tests + verification anchor 5 (single-batch overfit, grad flow).

KD identity check: with teacher == student, renormalized top-K KD equals
-log(sum of student top-K probs) analytically — 0 exactly at full coverage.
"""

import torch

from cambia.losses import (
    balance_and_z_losses,
    chunked_lm_losses,
    extract_topk,
    teacher_topk_agreement,
)
from cambia.modeling_cambia import cambiafy
from cambia.router import router_factory_from_config
from tests.conftest import requires_mps
from tests.test_model_wrap import _tiny_gemma, _tiny_pk_cfg

V_TINY = 160


def _lm_inputs(device, n=48, d=16, v=64, seed=0):
    torch.manual_seed(seed)
    torch.mps.manual_seed(seed)
    hidden = torch.randn(n, d, device=device, requires_grad=True)
    w = torch.randn(v, d, device=device)
    targets = torch.randint(0, v, (n,), device=device)
    mask = torch.ones(n, dtype=torch.bool, device=device)
    return hidden, w, targets, mask


@requires_mps
def test_kd_self_teacher_analytic(mps_guard):
    device = mps_guard
    hidden, w, targets, mask = _lm_inputs(device)
    with torch.no_grad():
        logits = torch.tanh((hidden @ w.T) / 30.0) * 30.0
    # Full coverage: KD == 0 exactly (renormalization is a no-op at K = V).
    vals, idx = extract_topk(logits, k=64)
    out = chunked_lm_losses(hidden, w, targets, mask, vals, idx, softcap=30.0)
    assert out["kd"].abs().item() < 1e-6
    # Partial coverage: KD == mean(-log S), S = student mass on its own top-K.
    vals8, idx8 = extract_topk(logits, k=8)
    out8 = chunked_lm_losses(hidden, w, targets, mask, vals8, idx8, softcap=30.0)
    s = torch.softmax(logits.float(), -1).gather(-1, idx8.to(torch.int64)).sum(-1)
    expected = (-torch.log(s)).mean().item()
    assert abs(out8["kd"].item() - expected) < 1e-5


@requires_mps
def test_chunked_equals_unchunked(mps_guard):
    device = mps_guard
    hidden, w, targets, mask = _lm_inputs(device)
    vals, idx = extract_topk(torch.randn(48, 64, device=device), k=8)
    a = chunked_lm_losses(hidden, w, targets, mask, vals, idx, chunk_tokens=7)
    b = chunked_lm_losses(hidden, w, targets, mask, vals, idx, chunk_tokens=48)
    assert torch.allclose(a["ce"], b["ce"], rtol=1e-6)
    assert torch.allclose(a["kd"], b["kd"], rtol=1e-6)


@requires_mps
def test_ce_masking(mps_guard):
    device = mps_guard
    hidden, w, targets, _ = _lm_inputs(device)
    mask = torch.zeros(48, dtype=torch.bool, device=device)
    mask[10:20] = True  # "assistant tokens" on a chat row
    out = chunked_lm_losses(hidden, w, targets, mask, softcap=None)
    with torch.no_grad():
        logits = (hidden @ w.T).float()
        manual = torch.nn.functional.cross_entropy(logits[10:20], targets[10:20])
    assert torch.allclose(out["ce"], manual, rtol=1e-6)
    assert out["ce_tokens"].item() == 10.0


@requires_mps
def test_chunked_path_matches_model_logits():
    """The trainer's hidden->chunked-logits path replicates Gemma4ForCausalLM
    (lm_head then cap*tanh(logits/cap)) within GEMM-tiling tolerance."""
    device = torch.device("mps")
    model = _tiny_gemma(device)
    ids = torch.randint(0, V_TINY, (2, 12), device=device)
    with torch.no_grad():
        want = model(ids).logits
        hidden = model.model(ids).last_hidden_state
        cap = model.config.final_logit_softcapping
        got = torch.tanh((hidden.reshape(-1, hidden.shape[-1]) @ model.lm_head.weight.T) / cap)
        got = (got * cap).reshape(want.shape)
    assert torch.allclose(got, want, atol=1e-5)


@requires_mps
def test_teacher_topk_agreement_check(mps_guard):
    device = mps_guard
    logits = torch.randn(32, 64, device=device)
    vals, idx = extract_topk(logits, 8)
    same = teacher_topk_agreement(vals, idx, vals, idx)
    assert same["agrees"] and same["index_overlap"] == 1.0
    other_vals, other_idx = extract_topk(-logits, 8)
    diff = teacher_topk_agreement(vals, idx, other_vals, other_idx)
    assert not diff["agrees"]


@requires_mps
def test_balance_and_z_losses():
    device = torch.device("mps")
    cfg = _tiny_pk_cfg()
    model = _tiny_gemma(device)
    wrapped = cambiafy(model, cfg, router_factory=router_factory_from_config(cfg))
    router = wrapped[0].router
    router.capture_aux = True
    x = torch.randn(2, 16, 32, device=device)
    router(x)
    out = balance_and_z_losses(
        router.last_aux,
        num_experts=cfg.model.num_experts,
        n1=cfg.router.sub_keys[0],
        n2=cfg.router.sub_keys[1],
        top_k=cfg.model.top_k,
        candidate_top_k=cfg.router.candidate_top_k,
    )
    assert torch.isfinite(out["lb"]) and torch.isfinite(out["z"])
    (out["lb"] + out["z"]).backward()
    assert router.w_q.weight.grad is not None and router.w_q.weight.grad.abs().sum() > 0
    assert router.k1.grad is not None and router.k2.grad is not None
    # A perfectly uniform candidate distribution scores lower than a collapsed one.
    n_tok, c = 64, cfg.router.candidate_top_k
    ids = torch.randint(0, 4, (n_tok, c), device=device)
    base_aux = {
        "s1": torch.zeros(n_tok, 4, device=device),
        "s2": torch.zeros(n_tok, 4, device=device),
        "cand_i1": ids,
        "cand_i2": ids,
        "selected_idx": None,
        "candidates": None,
    }
    uniform = dict(base_aux)
    uniform["candidates"] = torch.zeros(n_tok, c * c, device=device)
    uniform["selected_idx"] = (
        torch.arange(n_tok * cfg.model.top_k, device=device).reshape(n_tok, -1) % 16
    )
    collapsed = dict(base_aux)
    collapsed["candidates"] = torch.zeros(n_tok, c * c, device=device)
    collapsed["selected_idx"] = torch.zeros(
        n_tok, cfg.model.top_k, dtype=torch.int64, device=device
    )
    args = dict(num_experts=16, n1=4, n2=4, top_k=cfg.model.top_k, candidate_top_k=c)
    lb_uniform = balance_and_z_losses(uniform, **args)["lb"].item()
    lb_collapsed = balance_and_z_losses(collapsed, **args)["lb"].item()
    assert lb_collapsed > lb_uniform


@requires_mps
def test_anchor5_grad_flow_and_single_batch_overfit():
    """Anchor 5 (brief §5.5): every trainable tensor receives grad and every frozen
    tensor has grad None; a single fixed batch overfits to near-zero CE within a
    budgeted step count, through the full chunked-loss + balance/z pipeline."""
    device = torch.device("mps")
    cfg = _tiny_pk_cfg()
    model = _tiny_gemma(device)
    wrapped = cambiafy(model, cfg, router_factory=router_factory_from_config(cfg))
    for w in wrapped:
        w.router.capture_aux = True

    torch.manual_seed(1)
    torch.mps.manual_seed(1)
    ids = torch.randint(0, V_TINY, (2, 17), device=device)  # 32 next-token targets
    inputs, targets = ids[:, :-1], ids[:, 1:].reshape(-1)
    mask = torch.ones_like(targets, dtype=torch.bool)
    cap = model.config.final_logit_softcapping

    adapters, routers = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (routers if ".router." in name else adapters).append(p)
    assert adapters and routers
    opt = torch.optim.AdamW([{"params": adapters, "lr": 1e-2}, {"params": routers, "lr": 3e-3}])

    def step_loss():
        hidden = model.model(inputs).last_hidden_state.reshape(-1, cfg.model.d_model)
        lm = chunked_lm_losses(
            hidden, model.lm_head.weight, targets, mask, softcap=cap, chunk_tokens=16
        )
        lb = torch.zeros((), device=device)
        z = torch.zeros((), device=device)
        for w in wrapped:
            out = balance_and_z_losses(
                w.router.last_aux,
                num_experts=cfg.model.num_experts,
                n1=cfg.router.sub_keys[0],
                n2=cfg.router.sub_keys[1],
                top_k=cfg.model.top_k,
                candidate_top_k=cfg.router.candidate_top_k,
            )
            lb = lb + out["lb"]
            z = z + out["z"]
        n_layers = len(wrapped)
        return lm["ce"] + 1e-3 * lb / n_layers + 1e-3 * z / n_layers, lm["ce"]

    # --- grad-flow check on the first step ---
    loss, ce0 = step_loss()
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"trainable {name} got no grad"
        else:
            assert p.grad is None, f"frozen {name} received a grad"
    a_grads = [
        p.grad.abs().sum().item() for n, p in model.named_parameters() if n.endswith(".adapter.A")
    ]
    assert all(g > 0 for g in a_grads), "A-table grads must be nonzero at step 1"
    opt.step()
    opt.zero_grad(set_to_none=True)

    # --- overfit budget ---
    budget, target_ce = 250, 0.10  # measured: ce<0.09 by step ~150
    final_ce = None
    for _step in range(budget):
        loss, ce = step_loss()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        final_ce = ce.item()
        if final_ce < target_ce:
            break
    assert final_ce < target_ce, (
        f"single-batch overfit missed budget: ce={final_ce:.3f} after {budget} steps "
        f"(initial {ce0.item():.3f})"
    )
    # U/V bases now receive gradient through the trained A (zero at step 1 by algebra).
    loss, _ = step_loss()
    loss.backward()
    uv = [
        p.grad.abs().sum().item()
        for n, p in model.named_parameters()
        if ".adapter." in n and not n.endswith(".A")
    ]
    assert all(g > 0 for g in uv), "U/V grads must flow once A is nonzero"
