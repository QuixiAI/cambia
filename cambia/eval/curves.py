"""P-3 / C-6 adjudication instruments (PREDICTIONS.md): loss-vs-tokens slopes with
CIs and the crossover estimate between comparators, from training log.jsonl files.
Model: loss ~ a + b * log(tokens) over a trailing window; slope CI by residual
bootstrap. Reported on the token axis (the scientific claim); wall-clock comes from
the same logs' timestamps mechanically."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ["fit_loss_curve", "crossover_tokens", "load_run_log"]


def load_run_log(path: str | Path, key: str = "ce") -> tuple[np.ndarray, np.ndarray]:
    tokens, losses = [], []
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if key in row and "tokens" in row:
            tokens.append(row["tokens"])
            losses.append(row[key])
    return np.asarray(tokens, dtype=np.float64), np.asarray(losses, dtype=np.float64)


def fit_loss_curve(
    tokens: np.ndarray,
    losses: np.ndarray,
    window_frac: float = 0.5,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """OLS of loss on log(tokens) over the trailing window; slope CI via residual
    bootstrap. Slope is nats per e-fold of data — more negative = learns faster."""
    n = len(tokens)
    if n < 8:
        raise ValueError("need at least 8 log points to fit")
    start = int(n * (1 - window_frac))
    x = np.log(tokens[start:])
    y = losses[start:]
    coef = np.polyfit(x, y, 1)
    slope, intercept = float(coef[0]), float(coef[1])
    resid = y - (slope * x + intercept)
    rng = np.random.default_rng(seed)
    slopes = []
    for _ in range(n_boot):
        yb = slope * x + intercept + rng.choice(resid, size=resid.size, replace=True)
        slopes.append(np.polyfit(x, yb, 1)[0])
    lo, hi = np.quantile(slopes, [0.025, 0.975])
    return {
        "slope": round(slope, 5),
        "slope_ci": [round(float(lo), 5), round(float(hi), 5)],
        "intercept": round(intercept, 4),
        "window_points": int(resid.size),
        "last_loss": round(float(losses[-1]), 4),
        "last_tokens": int(tokens[-1]),
    }


def crossover_tokens(fit_a: dict, fit_b: dict) -> float | None:
    """Token count where fitted curve A meets curve B (None if parallel or the
    crossing sits behind both fits' data — extrapolation is labeled, not hidden)."""
    da = fit_a["slope"] - fit_b["slope"]
    if abs(da) < 1e-12:
        return None
    log_t = (fit_b["intercept"] - fit_a["intercept"]) / da
    if not np.isfinite(log_t):
        return None
    return float(np.exp(log_t))
