"""Performance harness (stage 7.5): staged, budget-aware fwd/bwd profile on mps.

Rebuilt after the OOM incident (DECISIONS #38). Discipline:
- torch.mps allocator budget applied FIRST; every section syncs and reports memory.
- Results are flushed to stdout AND appended to a JSON-lines file per section, so a
  failure mid-run still leaves the completed sections on disk.
- Backward is measured at T=1024 WITH activation checkpointing; the T=4096 backward
  runs only if the linear projection of its peak fits the budget.
- The teacher is measured only under --teacher-only, in its own process, nothing
  else resident.

CLI:  python -m cambia.bench [--config ...] [--profile ...] [--out FILE]
      python -m cambia.bench --teacher-only
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from cambia.config import CambiaConfig


def _sync() -> None:
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def timeit(fn, warmup: int = 2, iters: int = 5) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    times = []
    for _ in range(iters):
        t0 = time.time()
        fn()
        _sync()
        times.append(time.time() - t0)
    return sorted(times)[len(times) // 2]


def _mem_gb() -> float:
    return torch.mps.current_allocated_memory() / 1e9


def _driver_gb() -> float:
    return torch.mps.driver_allocated_memory() / 1e9


def _phys_gb() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9


class _Report:
    def __init__(self, out_path: Path):
        self.path = out_path
        self.data: dict = {}
        out_path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, **kv) -> None:
        self.data.update(kv)
        print(json.dumps(kv), flush=True)
        with self.path.open("a") as f:
            f.write(json.dumps(kv) + "\n")


def bench_student(cfg: CambiaConfig, out_path: Path) -> dict:
    from transformers import AutoTokenizer

    from cambia.losses import chunked_lm_losses
    from cambia.modeling_cambia import cambiafy
    from cambia.router import router_factory_from_config
    from cambia.trunk import apply_memory_budget, load_trunk

    apply_memory_budget(cfg.run.mps_memory_fraction)
    budget_gb = cfg.run.mps_memory_fraction * _phys_gb()
    rep = _Report(out_path)
    rep.add(section="setup", budget_gb=round(budget_gb, 1), phys_gb=round(_phys_gb(), 1))

    device = torch.device("mps")
    seq = cfg.data.seq_len
    tok = AutoTokenizer.from_pretrained(cfg.data.tokenizer, revision=cfg.data.tokenizer_revision)
    ids_full = tok(("Performance is measured, not imagined. " * 800), return_tensors="pt").input_ids
    ids_full = ids_full[0, : seq + 1].unsqueeze(0).to(device)

    model = load_trunk(cfg, device="mps")
    rep.add(section="trunk_loaded", mem_gb=round(_mem_gb(), 2))

    inputs = ids_full[:, :-1]
    n_tok = inputs.numel()
    with torch.no_grad():
        t = timeit(lambda: model.model(inputs, use_cache=False))
    rep.add(section="trunk_fwd", tok_s=round(n_tok / t, 1), ms=round(t * 1e3, 1))

    wrapped = cambiafy(model, cfg, router_factory=router_factory_from_config(cfg))
    rep.add(section="wrapped", mem_gb=round(_mem_gb(), 2))
    with torch.no_grad():
        t2 = timeit(lambda: model.model(inputs, use_cache=False))
    rep.add(
        section="cambia_fwd",
        tok_s=round(n_tok / t2, 1),
        ms=round(t2 * 1e3, 1),
        overhead_vs_trunk=round(t2 / t, 3),
    )

    # Per-layer micro (no_grad, bounded)
    d = model.config.text_config.hidden_size
    x_real = torch.randn(1, seq, d, device=device, dtype=next(model.parameters()).dtype) * 0.5
    for name, li in [("narrow", 0), ("wide", 20)]:
        w = wrapped[li]
        with torch.no_grad():
            t_frozen = timeit(lambda w=w: w.mlp(x_real))
            t_cambia = timeit(lambda w=w: w(x_real))
        rep.add(
            section=f"layer_{name}",
            frozen_ms=round(t_frozen * 1e3, 2),
            cambia_ms=round(t_cambia * 1e3, 2),
            ratio=round(t_cambia / t_frozen, 2),
        )
    x_small = x_real[:, :64]
    with torch.no_grad():
        t_small = timeit(lambda: wrapped[0](x_small), iters=10)
    rep.add(section="layer_narrow_T64", cambia_ms=round(t_small * 1e3, 2))
    x_real = x_small = None  # drop refs before the loss section

    # Loss path in isolation (fwd no_grad; fwd+bwd on a detached leaf)
    cap = model.config.text_config.final_logit_softcapping
    with torch.no_grad():
        hidden0 = model.model(inputs, use_cache=False).last_hidden_state.reshape(-1, d)
    targets = ids_full[:, 1:].reshape(-1)
    mask = torch.ones_like(targets, dtype=torch.bool)

    def loss_fwd():
        with torch.no_grad():
            chunked_lm_losses(hidden0, model.lm_head.weight, targets, mask, softcap=cap)

    rep.add(section="loss_fwd", ms=round(timeit(loss_fwd) * 1e3, 1))
    leaf = hidden0.detach().clone().requires_grad_(True)

    def loss_fwd_bwd():
        lm = chunked_lm_losses(leaf, model.lm_head.weight, targets, mask, softcap=cap)
        lm["ce"].backward()
        leaf.grad = None

    rep.add(section="loss_fwd_bwd", ms=round(timeit(loss_fwd_bwd) * 1e3, 1))
    hidden0 = leaf = None  # drop refs before the backward section
    torch.mps.empty_cache()

    # Backward: T=1024 first, WITH activation checkpointing; project before 4096.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()  # HF checkpointing engages only in train mode (DECISIONS #38)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, fused=True)

    def step_at(width: int):
        sub_in = ids_full[:, : width + 1][:, :-1]
        sub_tg = ids_full[:, 1 : width + 1].reshape(-1)
        sub_mk = torch.ones_like(sub_tg, dtype=torch.bool)

        def fn():
            hidden = model.model(sub_in, use_cache=False).last_hidden_state.reshape(-1, d)
            lm = chunked_lm_losses(hidden, model.lm_head.weight, sub_tg, sub_mk, softcap=cap)
            lm["ce"].backward()
            model.zero_grad(set_to_none=True)

        return fn, sub_in.numel()

    base_mem = _mem_gb()
    fn1k, n1k = step_at(1024)
    t1k = timeit(fn1k, warmup=1, iters=3)
    peak1k = _mem_gb()
    rep.add(
        section="student_step_T1024_ckpt",
        tok_s=round(n1k / t1k, 1),
        mem_before_gb=round(base_mem, 2),
        mem_after_gb=round(peak1k, 2),
        driver_gb=round(_driver_gb(), 2),
    )
    projected = base_mem + max(_driver_gb() - base_mem, peak1k - base_mem) * (seq / 1024) * 1.5
    rep.add(
        section="projection_T4096", projected_gb=round(projected, 2), budget_gb=round(budget_gb, 1)
    )
    if projected < budget_gb * 0.85:
        fn4k, n4k = step_at(seq)
        t4k = timeit(fn4k, warmup=1, iters=3)
        rep.add(
            section="student_step_T4096_ckpt",
            tok_s=round(n4k / t4k, 1),
            mem_after_gb=round(_mem_gb(), 2),
            driver_gb=round(_driver_gb(), 2),
        )

        def with_opt():
            fn4k()
            opt.step()
            opt.zero_grad(set_to_none=True)

        t_opt = timeit(with_opt, warmup=1, iters=3)
        rep.add(
            section="optimizer",
            step_tok_s=round(n4k / t_opt, 1),
            optimizer_ms=round((t_opt - t4k) * 1e3, 1),
            mem_after_gb=round(_mem_gb(), 2),
        )
    else:
        rep.add(
            section="student_step_T4096_ckpt", skipped=f"projected {projected:.1f}GB over budget"
        )
    return rep.data


def bench_teacher(cfg: CambiaConfig, out_path: Path) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from cambia.cache_teacher import teacher_topk_for_sequences
    from cambia.trunk import apply_memory_budget

    apply_memory_budget(cfg.run.mps_memory_fraction)
    rep = _Report(out_path)
    teacher = AutoModelForCausalLM.from_pretrained(
        cfg.losses.teacher_model, revision=cfg.losses.teacher_revision, dtype=torch.bfloat16
    )
    teacher.requires_grad_(False)
    teacher.eval().to("mps")
    rep.add(section="teacher_loaded", mem_gb=round(_mem_gb(), 2))
    tok = AutoTokenizer.from_pretrained(cfg.data.tokenizer, revision=cfg.data.tokenizer_revision)
    ids = tok(("Performance is measured, not imagined. " * 800), return_tensors="pt").input_ids
    ids = ids[0, : cfg.data.seq_len + 1].unsqueeze(0).to("mps")
    t = timeit(
        lambda: teacher_topk_for_sequences(teacher, ids, cfg.losses.kd_top_k), warmup=1, iters=3
    )
    rep.add(section="teacher_topk", tok_s=round((ids.numel() - 1) / t, 1))
    return rep.data


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cambia performance bench (stage 7.5).")
    parser.add_argument("--config", type=Path, default=Path("configs/cambia_primary.yaml"))
    parser.add_argument("--profile", type=Path, default=Path("profiles/metal_pilot.yaml"))
    parser.add_argument("--out", type=Path, default=Path("report/bench.jsonl"))
    parser.add_argument("--teacher-only", action="store_true")
    args = parser.parse_args(argv)
    cfg = CambiaConfig.from_yaml(args.config, profile=args.profile)
    if args.teacher_only:
        bench_teacher(cfg, args.out)
    else:
        bench_student(cfg, args.out)


if __name__ == "__main__":
    main()
