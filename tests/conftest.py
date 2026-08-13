"""Suite fixtures. The verification anchors are MPS-only (amendment 1 §2):
they SKIP where MPS is absent — never fall back to CPU — and the mps_guard fixture
fails any anchor that creates a non-scalar tensor off the mps device."""

import pytest
import torch

HAS_MPS = torch.backends.mps.is_available()

requires_mps = pytest.mark.skipif(
    not HAS_MPS,
    reason="verification anchors run on MPS only (amendment 1 §2); no CPU fallback",
)

_FACTORIES = [
    "tensor",
    "zeros",
    "ones",
    "empty",
    "randn",
    "rand",
    "randint",
    "arange",
    "linspace",
    "full",
    "eye",
    "randperm",
]


@pytest.fixture
def mps_guard(monkeypatch):
    """Device 'mps', plus teardown assertion that every tensor a test created via the
    torch factory functions lives on mps. Scalar (0-dim) tensors are exempt — they are
    host-side glue, not compute."""
    if not HAS_MPS:
        pytest.skip("MPS unavailable")
    created: list[tuple[str, str]] = []

    def wrap(name, orig):
        def f(*args, **kwargs):
            out = orig(*args, **kwargs)
            if isinstance(out, torch.Tensor) and out.dim() >= 1:
                created.append((name, out.device.type))
            return out

        return f

    for name in _FACTORIES:
        monkeypatch.setattr(torch, name, wrap(name, getattr(torch, name)))
    yield torch.device("mps")
    off = [(n, d) for n, d in created if d != "mps"]
    assert not off, f"anchor created tensors off mps (amendment 1 §2): {off[:8]}"
