"""Stage-7 trainer tests: step mechanics, schedule, staged arm, checkpoint
round-trip, and RESUME DETERMINISM (brief §9) — tiny model, synthetic stream."""

import torch

from cambia.config import CambiaConfig
from cambia.data import PackedSequence
from cambia.train import Trainer
from tests.conftest import requires_mps
from tests.test_model_wrap import _tiny_gemma

SEQ = 16


def _train_cfg(variant="product_key", **run_overrides) -> CambiaConfig:
    run = {
        "run_name": "tiny-train-test",
        "device": "mps",
        "token_budget": 10_000_000,
        "global_batch_tokens": 2 * SEQ,  # accum 1 at micro_batch_seqs=2
        "micro_batch_seqs": 2,
        "telemetry_every_steps": 10_000,  # off for unit tests (probe needs network)
        "checkpoint_every_steps": 10_000,
    }
    run.update(run_overrides)
    router = {
        "product_key": {
            "variant": "product_key",
            "query_dim": 8,
            "sub_keys": [4, 4],
            "candidate_top_k": 4,
        },
        "staged": {
            "variant": "staged",
            "query_dim": 8,
            "sub_keys": [4, 4],
            "candidate_top_k": 4,
            "staged_freeze_tokens": 5 * 2 * SEQ,  # unfreeze after ~5 steps
        },
    }[variant]
    return CambiaConfig.from_dict(
        {
            "run": run,
            "model": {
                "d_model": 32,
                "n_layers": 4,
                "d_ff": 48,
                "n_wide_layers": 2,
                "num_experts": 16,
                "top_k": 8,
                "rank": 4,
            },
            "router": router,
            "losses": {"lambda_kd": 0.0, "alpha_lb": 1e-3, "alpha_z": 1e-3},
            "optim": {"warmup_tokens": 4 * 2 * SEQ, "final_lr_fraction": 0.1},
            "data": {"seq_len": SEQ},
        }
    )


def _synth_stream_factory():
    """Deterministic infinite PackedSequence stream (no shared RNG state)."""

    def factory():
        def gen():
            i = 0
            while True:
                base = (i * 37) % 100
                ids = [(base + j * 13) % 160 for j in range(SEQ + 1)]
                yield PackedSequence(input_ids=ids, ce_mask=[1] * (SEQ + 1))
                i += 1

        return gen()

    return factory


def _make_trainer(tmp_path, variant="product_key", tag="a", **run_overrides) -> Trainer:
    cfg = _train_cfg(variant, **run_overrides)
    model = _tiny_gemma(torch.device("mps"))  # deterministic construction (seed 0)
    return Trainer(
        cfg,
        model=model,
        stream_factory=_synth_stream_factory(),
        out_dir=tmp_path / tag,
    )


@requires_mps
def test_train_steps_and_schedule(tmp_path):
    trainer = _make_trainer(tmp_path, telemetry_every_steps=10_000)
    hist = trainer.train(max_steps=6)
    assert len(hist) == 6
    assert all(h["loss"] == h["loss"] for h in hist)  # finite
    assert hist[0]["tokens"] == 2 * SEQ and hist[5]["tokens"] == 12 * SEQ
    # token-based warmup: lr_scale climbs over the first 4 steps then decays on cosine
    assert hist[0]["lr_scale"] < hist[1]["lr_scale"] <= 1.0
    assert (tmp_path / "a" / "log.jsonl").exists()
    # balance/z losses were live (product-key + alphas > 0)
    assert hist[0]["lb"] != 0.0 and hist[0]["z"] != 0.0


@requires_mps
def test_resume_determinism(tmp_path):
    """Brief §9 resume test, formulated at the layer that is actually deterministic
    (DECISIONS #37): the checkpoint boundary is BITWISE (params + optimizer moments
    reload exactly); the continued trajectory matches an uninterrupted run's losses
    exactly and its params within the measured cross-instance MPS noise floor
    (~3e-8 after 6 steps with NO checkpoint involved — the backward pass is
    ULP-variant across model instances, so bitwise cross-instance equality is not
    achievable on this platform and is not a property of checkpointing)."""
    straight = _make_trainer(tmp_path, tag="straight")
    hist_a = straight.train(max_steps=6)

    interrupted = _make_trainer(tmp_path, tag="interrupted")
    hist_b1 = interrupted.train(max_steps=3)
    ckpt = interrupted.save_checkpoint("t3")

    resumed = _make_trainer(tmp_path, tag="resumed")
    resumed.load_checkpoint(ckpt)
    assert resumed.state == {"step": 3, "tokens": 6 * SEQ, "micros": 3}
    # Checkpoint-boundary fidelity: BITWISE vs the trainer that saved.
    pi = dict(interrupted.model.named_parameters())
    pr = dict(resumed.model.named_parameters())
    for name, p in pi.items():
        if p.requires_grad:
            assert torch.equal(p, pr[name]), f"load broke {name}"
    si = interrupted.opt.state_dict()["state"]
    sr = resumed.opt.state_dict()["state"]
    for k in si:
        for key, v in si[k].items():
            assert torch.equal(v.cpu(), sr[k][key].cpu()), f"opt state {k}/{key}"

    hist_b2 = resumed.train(max_steps=3)
    losses_a = [h["loss"] for h in hist_a]
    losses_b = [h["loss"] for h in hist_b1] + [h["loss"] for h in hist_b2]
    assert losses_a == losses_b, f"resume diverged: {losses_a} vs {losses_b}"
    pa = dict(straight.model.named_parameters())
    pb = dict(resumed.model.named_parameters())
    for name, p in pa.items():
        if p.requires_grad:
            d = (p - pb[name]).abs().max().item()
            assert d < 1e-6, f"{name} diverged beyond platform noise: {d:.3e}"


@requires_mps
def test_staged_arm_freezes_then_unfreezes(tmp_path):
    trainer = _make_trainer(tmp_path, variant="staged", tag="staged")
    trainer.train(max_steps=2)  # staged_init on first batch; still frozen
    assert trainer._staged_frozen
    assert all(not p.requires_grad for w in trainer.wrapped for p in w.router.parameters())
    trainer.train(max_steps=4)  # crosses staged_freeze_tokens (5 steps)
    assert not trainer._staged_frozen
    assert all(p.requires_grad for w in trainer.wrapped for p in w.router.parameters())


@requires_mps
def test_budget_cap_stops_training(tmp_path):
    trainer = _make_trainer(tmp_path, tag="capped", token_budget_cap=3 * 2 * SEQ)
    hist = trainer.train()
    assert len(hist) == 3  # stopped exactly at the effective budget
