"""Capture ratio (plan §6, the C-5 primary metric) as a generic two-baseline
comparator with bootstrap CIs, denominators reported, and denominator-significance
gating: C_gap = (Q_model - Q_floor) / (Q_ceiling - Q_floor). For losses (lower is
better) the same formula runs on negated values. Evals whose floor-to-ceiling
denominator is not statistically real DO NOT gate (plan §6; amendment 2 §2)."""

from __future__ import annotations

import numpy as np

from cambia.eval.precheck import gap_with_ci

__all__ = ["capture_ratio_with_ci"]


def capture_ratio_with_ci(
    q_model,
    q_floor,
    q_ceiling,
    higher_is_better: bool = False,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Paired per-sequence scores for the model, the floor (E2B), and the ceiling
    (E4B) over the SAME sequences. Returns the capture point estimate, its
    percentile-bootstrap CI, the denominator gap with its CI, and `gates` — whether
    the denominator is significant enough for this eval to count."""
    sign = 1.0 if higher_is_better else -1.0
    m = sign * np.asarray(q_model, dtype=np.float64)
    f = sign * np.asarray(q_floor, dtype=np.float64)
    c = sign * np.asarray(q_ceiling, dtype=np.float64)
    if not (m.shape == f.shape == c.shape) or m.ndim != 1 or m.size < 2:
        raise ValueError("expected three equal-length 1-D per-sequence score arrays")

    denom_stats = gap_with_ci(c, f, n_boot=n_boot, seed=seed, alpha=alpha)  # ceiling - floor
    num = m - f
    den = c - f
    point = float(num.mean() / den.mean()) if den.mean() != 0 else float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m.size, size=(n_boot, m.size))
    boot_den = den[idx].mean(axis=1)
    valid = boot_den != 0
    boot = num[idx].mean(axis=1)[valid] / boot_den[valid]
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {
        "capture": round(point, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
        "denominator_gap": round(denom_stats["gap"], 5),
        "denominator_ci": [round(denom_stats["ci_lo"], 5), round(denom_stats["ci_hi"], 5)],
        "n_sequences": int(m.size),
        "gates": bool(denom_stats["significant"]),
    }
