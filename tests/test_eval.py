"""Stage-8 eval-module tests: capture comparator, zero-A eval identity, dominant-
expert slicing, routing trace, serving smoke, P-3 curves — tiny model, offline."""

import json

import numpy as np
import pytest
import torch

from cambia.eval.capture import capture_ratio_with_ci
from cambia.eval.curves import crossover_tokens, fit_loss_curve, load_run_log
from cambia.eval.heldout import per_sequence_ce, worst_decile_by_expert
from cambia.eval.serving import serving_bench
from cambia.eval.trace import generate_with_trace
from cambia.modeling_cambia import cambiafy
from cambia.router import router_factory_from_config
from tests.conftest import requires_mps
from tests.test_model_wrap import _tiny_cambia_cfg, _tiny_gemma, _tiny_pk_cfg


def test_capture_ratio_comparator():
    rng = np.random.default_rng(0)
    floor = rng.normal(3.0, 0.05, 256)  # E2B losses
    ceil = floor - 0.4  # E4B: 0.4 nats better
    model = floor - 0.1 + rng.normal(0, 0.02, 256)  # captures ~25%, noisy
    out = capture_ratio_with_ci(model, floor, ceil)
    assert out["gates"]
    assert abs(out["capture"] - 0.25) < 0.03
    assert out["ci_lo"] <= out["capture"] <= out["ci_hi"] and out["ci_hi"] > out["ci_lo"]
    # insignificant denominator must NOT gate (noise centered: exactly-null gap)
    null_gap = rng.normal(0, 0.05, 256)
    null_gap -= null_gap.mean()
    weak = capture_ratio_with_ci(floor + rng.normal(0, 0.01, 256), floor, floor + null_gap)
    assert not weak["gates"]


@requires_mps
def test_zero_a_eval_identity_tiny():
    """Build-order stage 8 gate: the eval pipeline scores zero-A Cambia and the
    bare trunk IDENTICALLY (per-sequence, bitwise-equal loss values)."""
    device = torch.device("mps")
    seqs = torch.randint(0, 160, (4, 17))
    model = _tiny_gemma(device)  # ONE instance: cross-instance MPS ULP variance
    cap = model.config.final_logit_softcapping  # would confound (DECISIONS #37)
    bare_losses, _ = per_sequence_ce(model, seqs, cap)
    # Hash config: uniform gates make zero-A exact on the fp32 tiny trunk (the PK
    # softmax form is bitwise only on bf16 trunks — anchor-4 structure mirrored).
    cfg = _tiny_cambia_cfg()
    cambiafy(model, cfg, router_factory=router_factory_from_config(cfg))
    wrap_losses, _ = per_sequence_ce(model, seqs, cap)
    assert torch.equal(bare_losses, wrap_losses)


@requires_mps
def test_dominant_expert_and_worst_decile():
    device = torch.device("mps")
    cfg = _tiny_pk_cfg()
    model = _tiny_gemma(device)
    wrapped = cambiafy(model, cfg, router_factory=router_factory_from_config(cfg))
    seqs = torch.randint(0, 160, (6, 17))
    losses, dom = per_sequence_ce(
        model, seqs, model.config.final_logit_softcapping, wrapped=wrapped
    )
    assert dom is not None and dom.shape == (6,) and int(dom.max()) < 16
    report = worst_decile_by_expert(losses, dom, min_group=1)
    assert report["groups"] >= 1
    assert report["worst_decile"][0]["mean"] >= report["overall_mean"] - 1e-6


@requires_mps
def test_routing_trace_shapes():
    device = torch.device("mps")
    cfg = _tiny_pk_cfg()
    model = _tiny_gemma(device)
    wrapped = cambiafy(model, cfg, router_factory=router_factory_from_config(cfg))
    prompt = torch.randint(0, 160, (2, 8))
    out_ids, trace = generate_with_trace(model, wrapped, prompt, max_new_tokens=5)
    assert out_ids.shape == (2, 13)
    assert len(trace) == 5
    assert trace[0]["experts"].shape == (len(wrapped), 2, cfg.model.top_k)
    assert trace[0]["gates"].shape == (len(wrapped), 2, cfg.model.top_k)
    # deterministic greedy decode + deterministic routing => identical repeat
    out2, trace2 = generate_with_trace(model, wrapped, prompt, max_new_tokens=5)
    assert torch.equal(out_ids, out2)
    assert torch.equal(trace[3]["experts"], trace2[3]["experts"])


@requires_mps
def test_serving_bench_smoke():
    device = torch.device("mps")
    model = _tiny_gemma(device)
    rates = serving_bench(model, vocab=160, batch_sizes=(1, 4), prompt_len=8, new_tokens=8)
    assert set(rates) == {1, 4} and all(v > 0 for v in rates.values())


def test_p3_curves(tmp_path):
    tokens = np.linspace(1e6, 1e8, 40)
    fast = 5.0 - 0.30 * np.log(tokens / 1e6)  # steeper learner
    slow = 4.8 - 0.20 * np.log(tokens / 1e6)  # better start, shallower slope
    for name, curve in [("fast", fast), ("slow", slow)]:
        with open(tmp_path / f"{name}.jsonl", "w") as f:
            for tk, ce in zip(tokens, curve, strict=True):
                f.write(json.dumps({"tokens": int(tk), "ce": float(ce)}) + "\n")
    ta, la = load_run_log(tmp_path / "fast.jsonl")
    tb, lb = load_run_log(tmp_path / "slow.jsonl")
    fit_a = fit_loss_curve(ta, la, window_frac=1.0)
    fit_b = fit_loss_curve(tb, lb, window_frac=1.0)
    assert fit_a["slope"] < fit_b["slope"] < 0  # fast learner has the steeper slope
    assert fit_a["slope_ci"][0] <= fit_a["slope"] <= fit_a["slope_ci"][1]
    cross = crossover_tokens(fit_a, fit_b)
    # curves cross where 5.0-0.3x = 4.8-0.2x -> x=2 -> tokens = 1e6*e^2 ~ 7.39e6
    assert cross is not None and 6.5e6 < cross < 8.5e6


def test_harness_task_pinning():
    from cambia.eval.harness import PINNED_TASKS, run_harness

    assert "ifeval" in PINNED_TASKS  # amendment 2 §5
    with pytest.raises(ValueError, match="unpinned"):
        run_harness(None, tasks=["mmlu", "not_a_pinned_task"])
