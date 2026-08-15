"""Telemetry math on controlled routing (tiny model, forced routers)."""

import json

import torch
from torch import nn

from cambia.telemetry import TelemetryRecorder
from tests.conftest import requires_mps
from tests.test_model_wrap import _tiny_cambia_cfg, _tiny_gemma

E = 16


class _ForcedRouter(nn.Module):
    """Routes every token to a fixed expert set with uniform gates."""

    def __init__(self, experts: list[int]):
        super().__init__()
        self.experts = experts

    def forward(self, x):
        shape = x.shape[:-1]
        idx = torch.tensor(self.experts, device=x.device).expand(*shape, len(self.experts))
        gates = torch.full(idx.shape, 1.0 / len(self.experts), device=x.device)
        return idx.contiguous(), gates


def _wrapped_model(experts):
    from cambia.modeling_cambia import cambiafy

    device = torch.device("mps")
    model = _tiny_gemma(device)
    cfg = _tiny_cambia_cfg()
    wrapped = cambiafy(model, cfg, router_factory=lambda i, d, dev: _ForcedRouter(experts))
    return model, wrapped


@requires_mps
def test_eocc_collapsed_vs_spread(tmp_path):
    device = torch.device("mps")
    probe = {"raw": [torch.randint(0, 160, (2, 12), device=device)]}

    # All tokens on the same 4 experts: E_occ == 4 exactly, R_route ~ small
    model, wrapped = _wrapped_model([0, 1, 2, 3])
    rec = TelemetryRecorder(len(wrapped), E, tmp_path / "t1.jsonl")
    line = rec.snapshot(model, wrapped, probe, step=1, tokens=0)
    assert abs(line["e_occ_mean"] - 4.0) < 1e-2
    assert line["churn"] is None  # first snapshot has no predecessor

    # identical second snapshot: churn exactly 0
    line2 = rec.snapshot(model, wrapped, probe, step=2, tokens=0)
    assert line2["churn_mean"] == 0.0

    # switch to a disjoint expert set: churn exactly 1
    for w in wrapped:
        w.router.experts = [4, 5, 6, 7]
    line3 = rec.snapshot(model, wrapped, probe, step=3, tokens=0)
    assert line3["churn_mean"] == 1.0

    # uniform gates over k=4: per-token gate entropy = ln 4
    assert abs(line3["gate_entropy_mean"] - torch.log(torch.tensor(4.0)).item()) < 1e-3

    lines = (tmp_path / "t1.jsonl").read_text().strip().split("\n")
    assert len(lines) == 3 and json.loads(lines[0])["step"] == 1


@requires_mps
def test_r_route_identical_gate_vectors(tmp_path):
    """Every token identical gate vector -> centered covariance ~ 0; PR defined by
    the clamp floor but E_occ still equals k. Sanity: no NaN, artifacts written."""
    device = torch.device("mps")
    model, wrapped = _wrapped_model([2, 9, 11, 14])
    rec = TelemetryRecorder(len(wrapped), E, tmp_path / "t2.jsonl")
    probe = {
        "a": [torch.randint(0, 160, (2, 8), device=device)],
        "b": [torch.randint(0, 160, (2, 8), device=device)],
    }
    line = rec.snapshot(model, wrapped, probe, step=1, tokens=0, artifact_dir=tmp_path / "art")
    assert line["r_route_mean"] == line["r_route_mean"]  # not NaN
    from safetensors.torch import load_file

    art = load_file(str(tmp_path / "art" / "occupancy_by_stratum.safetensors"))
    assert art["mass_by_stratum"].shape == (2, len(wrapped), E)
