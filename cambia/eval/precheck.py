"""Denominator pre-check (amendment 2 §2) — gates every KD run.

Health check on the -it pair: the E2B-it -> E4B-it per-token loss gap on (a) held-out
web slices and (b) an instruct-formatted eval slice. Four forward passes, no training.
Expectation on record: the gap is thinner on raw web text than the base pair's would
have been; the plan's denominator-significance gating absorbs this (weak-denominator
evals do not gate; C_gap reads from wherever the gap is statistically real — for this
pair, likely the instruction-shaped evals). Both gaps + CIs go in the memo
(report/denominator_precheck_memo.md).

The statistics live here and are tested now; the model/data wiring lands with the
data pipeline (stage 6), which precedes the first KD-bearing run — so the gate holds.
"""

from __future__ import annotations

import numpy as np

__all__ = ["gap_with_ci"]


def gap_with_ci(
    weak_losses: np.ndarray,
    strong_losses: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Bootstrap CI for the paired per-sequence loss gap (weak - strong).

    Inputs are per-sequence mean losses over the SAME sequences (paired); the gap is
    the KD denominator's numerator-free health read. Returns the gap, the
    (1-alpha) percentile CI, and whether the CI excludes zero ("significant" in the
    plan §6 denominator-gating sense).
    """
    weak = np.asarray(weak_losses, dtype=np.float64)
    strong = np.asarray(strong_losses, dtype=np.float64)
    if weak.shape != strong.shape or weak.ndim != 1 or weak.size < 2:
        raise ValueError("expected two equal-length 1-D arrays of per-sequence losses (n >= 2)")
    diffs = weak - strong
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
    boot = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    gap = float(diffs.mean())
    return {
        "gap": gap,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n_sequences": int(diffs.size),
        "significant": bool(lo > 0.0 or hi < 0.0),
    }


def run_precheck(cfg, seqs_per_source: int = 24, sources: list[str] | None = None) -> dict:
    """The runnable denominator pre-check (amendment 2 §2): E2B-it (bare trunk) vs
    E4B-it per-sequence CE gaps on held-out slices. Four forward passes, no
    training. The instruct-formatted slice is PENDING the instruct-dataset pin —
    reported as such, never silently skipped. Results fill
    report/denominator_precheck_memo.md; no KD run starts before this is green.
    """
    import torch
    from transformers import AutoModelForCausalLM

    from cambia.eval.heldout import per_source_heldout
    from cambia.trunk import apply_memory_budget, load_trunk

    apply_memory_budget(cfg.run.mps_memory_fraction)
    student = load_trunk(cfg, device="mps")  # bare trunk: the E2B-it floor
    student_losses = per_source_heldout(student, cfg, seqs_per_source, sources=sources)
    del student
    torch.mps.empty_cache()

    teacher = AutoModelForCausalLM.from_pretrained(
        cfg.losses.teacher_model, revision=cfg.losses.teacher_revision, dtype=torch.bfloat16
    )
    teacher.requires_grad_(False)
    teacher.eval().to("mps")
    teacher_losses = per_source_heldout(teacher, cfg, seqs_per_source, sources=sources)
    del teacher
    torch.mps.empty_cache()

    out: dict = {"slices": {}, "instruct_slice": "PENDING instruct-dataset pin (amendment 2 §3.1)"}
    import numpy as np

    for repo in student_losses:
        s = np.asarray(student_losses[repo]["seq_losses"])
        t = np.asarray(teacher_losses[repo]["seq_losses"])
        stats = gap_with_ci(s, t)  # weak(E2B) - strong(E4B): positive = real headroom
        out["slices"][repo] = {
            "e2b_mean": student_losses[repo]["mean"],
            "e4b_mean": teacher_losses[repo]["mean"],
            **stats,
        }
    out["any_significant"] = any(v["significant"] for v in out["slices"].values())
    return out
