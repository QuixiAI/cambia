"""Denominator pre-check statistics (amendment 2 §2): gap + bootstrap CI."""

import numpy as np
import pytest

from cambia.eval.precheck import gap_with_ci


def test_clear_gap_is_significant():
    rng = np.random.default_rng(7)
    strong = rng.normal(2.0, 0.05, size=256)
    weak = strong + 0.30  # E2B-it worse than E4B-it by 0.3 nats, tight noise
    out = gap_with_ci(weak, strong, seed=0)
    assert out["significant"]
    assert out["ci_lo"] > 0.25 and out["ci_hi"] < 0.35
    assert abs(out["gap"] - 0.30) < 1e-9  # paired: noise cancels exactly


def test_zero_gap_is_not_significant():
    rng = np.random.default_rng(7)
    strong = rng.normal(2.0, 0.05, size=256)
    weak = strong + rng.normal(0.0, 0.05, size=256)  # no real gap
    out = gap_with_ci(weak, strong, seed=0)
    assert not out["significant"]
    assert out["ci_lo"] < 0.0 < out["ci_hi"]


def test_deterministic_under_seed():
    rng = np.random.default_rng(3)
    strong = rng.normal(2.0, 0.1, size=64)
    weak = strong + 0.1
    assert gap_with_ci(weak, strong, seed=11) == gap_with_ci(weak, strong, seed=11)


def test_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        gap_with_ci(np.ones(4), np.ones(5))
    with pytest.raises(ValueError):
        gap_with_ci(np.ones((2, 2)), np.ones((2, 2)))
