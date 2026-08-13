"""Stage-2 unit tests: freeze audit, geometry cross-check, tensor manifest.

Offline by design — synthetic modules and tiny safetensors files. The audit against
the real pinned checkpoint is the local stage-2 gate (python -m cambia.trunk ...).
"""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from cambia.trunk import (
    PLAN_GEOMETRY,
    TrunkError,
    freeze_all,
    freeze_audit,
    tensor_manifest,
    verify_geometry,
)


def _tiny_model() -> nn.Module:
    return nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 4))


def test_freeze_audit_passes_when_frozen():
    m = _tiny_model()
    freeze_all(m)
    audit = freeze_audit(m, expect_trainable=0)
    assert audit["trainable_params"] == 0
    assert audit["total_params"] == sum(p.numel() for p in m.parameters())


def test_freeze_audit_names_offenders():
    m = _tiny_model()
    freeze_all(m)
    list(m.parameters())[0].requires_grad_(True)
    with pytest.raises(TrunkError, match="trainable"):
        freeze_audit(m, expect_trainable=0)


def test_geometry_match_and_mismatch():
    good = SimpleNamespace(**PLAN_GEOMETRY)
    assert verify_geometry(good) == []
    assert verify_geometry(SimpleNamespace(text_config=good)) == []  # nested text_config

    bad = SimpleNamespace(**{**PLAN_GEOMETRY, "num_hidden_layers": 30})
    (mm,) = verify_geometry(bad)
    assert mm == {"field": "num_hidden_layers", "plan": 35, "checkpoint": 30}


def test_geometry_per_layer_lists():
    cfg = SimpleNamespace(**{**PLAN_GEOMETRY, "intermediate_size": [6144] * 35})
    assert verify_geometry(cfg) == []
    cfg2 = SimpleNamespace(**{**PLAN_GEOMETRY, "intermediate_size": [6144] * 34 + [4096]})
    assert verify_geometry(cfg2)[0]["field"] == "intermediate_size"


# transformers 5 heterogeneity: per-layer attrs raise on global access (matched by name).
_Ambiguous = type("AmbiguousGlobalPerLayerAttributeError", (Exception,), {})


class _HeteroConfig:
    """Mimics a transformers-5 heterogeneous config: head_dim is per-layer only."""

    def __init__(self, head_dims):
        for k, v in PLAN_GEOMETRY.items():
            if k != "head_dim":
                object.__setattr__(self, k, v)
        object.__setattr__(
            self, "per_layer_config", [SimpleNamespace(head_dim=d) for d in head_dims]
        )

    def __getattribute__(self, name):
        if name == "head_dim":
            raise _Ambiguous("'head_dim' is a per-layer attribute")
        return object.__getattribute__(self, name)


def test_geometry_heterogeneous_per_layer_config():
    assert verify_geometry(_HeteroConfig([256] * 35)) == []
    (mm,) = verify_geometry(_HeteroConfig([256] * 30 + [128] * 5))
    assert mm["field"] == "head_dim" and 128 in mm["checkpoint"]


def test_tensor_manifest_stable_and_dtype_aware(tmp_path):
    tensors = {
        "layer.weight": torch.arange(24, dtype=torch.float32).reshape(4, 6),
        "layer.bias_bf16": torch.linspace(-1, 1, 8).to(torch.bfloat16),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    m1 = tensor_manifest(tmp_path)
    m2 = tensor_manifest(tmp_path)
    assert m1 == m2  # deterministic
    assert m1["n_tensors"] == 2
    entry = m1["tensors"]["layer.bias_bf16"]
    assert entry["dtype"] == "bfloat16" and entry["shape"] == [8]
    assert len(entry["sha256"]) == 64

    # A one-element change must change exactly that tensor's hash.
    tensors["layer.weight"][0, 0] = 99.0
    save_file(tensors, str(tmp_path / "model.safetensors"))
    m3 = tensor_manifest(tmp_path)
    assert m3["tensors"]["layer.weight"]["sha256"] != m1["tensors"]["layer.weight"]["sha256"]
    assert m3["tensors"]["layer.bias_bf16"] == m1["tensors"]["layer.bias_bf16"]


def test_tensor_manifest_requires_shards(tmp_path):
    with pytest.raises(TrunkError, match="no safetensors"):
        tensor_manifest(tmp_path)
