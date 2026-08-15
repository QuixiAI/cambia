"""Routing-health telemetry (brief §8, plan §4.5) — wired from step 0.

Per snapshot, over pinned probe batches: per-layer gate-weighted occupancy pi ->
E_occ = exp(-sum pi ln pi); CENTERED gate-vector covariance participation ratio
R_route = (tr C)^2 / ||C||_F^2 (no eigendecomposition — trace identities only, so
no linalg and no CPU-fallback risk); mean router entropy; Jaccard churn of top-k
selections vs the previous snapshot on a fixed token subsample; occupancy split by
probe stratum (chat vs raw is P-1's quarantine instrument). Everything lands in
JSONL; the per-stratum heatmap tensor is dumped as an artifact.

Determinism notes: gate mass uses per-row scatter into DISTINCT columns (top-k ids
are unique per token — no atomic collisions, so the scatter is deterministic); the
covariance accumulates via dense [T, E] GEMMs (DECISIONS #33d discipline).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

__all__ = ["TelemetryRecorder"]


class TelemetryRecorder:
    def __init__(
        self,
        n_layers: int,
        num_experts: int,
        jsonl_path: str | Path,
        churn_tokens: int = 32768,
    ):
        self.n_layers = n_layers
        self.num_experts = num_experts
        self.jsonl_path = Path(jsonl_path)
        self.churn_tokens = churn_tokens
        self.prev_topk: list[torch.Tensor] | None = None

    @torch.no_grad()
    def snapshot(
        self,
        model: torch.nn.Module,
        wrapped: list,
        probe_batches: dict[str, list[torch.Tensor]],
        step: int,
        tokens: int,
        artifact_dir: str | Path | None = None,
    ) -> dict:
        """Run the probe set through the model, collect routing stats, append JSONL.

        probe_batches: stratum name -> list of [B, L] input-id tensors (inputs only,
        already shifted). The trunk runs WITHOUT the lm_head (routing needs no
        logits).
        """
        e = self.num_experts
        dev = next(model.parameters()).device
        mass = torch.zeros(self.n_layers, e, device=dev)
        strata = sorted(probe_batches)
        mass_by_stratum = torch.zeros(len(strata), self.n_layers, e, device=dev)
        cov = torch.zeros(self.n_layers, e, e, device=dev)
        gate_sum = torch.zeros(self.n_layers, e, device=dev)
        ent_sum = torch.zeros(self.n_layers, device=dev)
        n_tok = 0
        topk_now: list[list[torch.Tensor]] = [[] for _ in wrapped]

        for w in wrapped:
            w.capture_routing = True
        try:
            for si, stratum in enumerate(strata):
                for batch in probe_batches[stratum]:
                    model.model(batch.to(dev), use_cache=False)
                    bt = batch.numel()
                    for li, w in enumerate(wrapped):
                        idx, gates = w.last_routing
                        flat_i = idx.reshape(-1, idx.shape[-1])  # [T, k]
                        flat_g = gates.reshape(-1, gates.shape[-1]).float()
                        g_dense = torch.zeros(flat_i.shape[0], e, device=dev)
                        # distinct columns per row: deterministic scatter
                        g_dense.scatter_(1, flat_i, flat_g)
                        layer_mass = g_dense.sum(0)
                        mass[li] += layer_mass
                        mass_by_stratum[si, li] += layer_mass
                        cov[li] += g_dense.T @ g_dense
                        gate_sum[li] += g_dense.sum(0)
                        ent_sum[li] += -(flat_g * flat_g.clamp_min(1e-12).log()).sum()
                        kept = self.churn_tokens - sum(t.shape[0] for t in topk_now[li])
                        if kept > 0:
                            topk_now[li].append(flat_i[:kept].to(torch.int32))
                    n_tok += bt
        finally:
            for w in wrapped:
                w.capture_routing = False

        pi = mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        e_occ = torch.exp(-(pi * pi.clamp_min(1e-12).log()).sum(-1))  # [L]
        mean_g = gate_sum / n_tok
        c = cov / n_tok - mean_g.unsqueeze(-1) * mean_g.unsqueeze(-2)  # centered
        tr = c.diagonal(dim1=-2, dim2=-1).sum(-1)
        fro2 = c.pow(2).sum(dim=(-2, -1))
        r_route = tr.pow(2) / fro2.clamp_min(1e-30)  # [L]
        entropy = ent_sum / n_tok  # mean per-token gate entropy per layer

        topk_cat = [torch.cat(t) if t else torch.empty(0, 1, dtype=torch.int32) for t in topk_now]
        churn = None
        if self.prev_topk is not None:
            per_layer = []
            for now, prev in zip(topk_cat, self.prev_topk, strict=True):
                n = min(now.shape[0], prev.shape[0])
                if n == 0:
                    continue
                a, b = now[:n], prev[:n]
                inter = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).sum(-1).float()
                union = 2 * a.shape[-1] - inter
                per_layer.append((1.0 - inter / union).mean().item())
            churn = per_layer
        self.prev_topk = topk_cat

        line = {
            "step": step,
            "tokens": tokens,
            "probe_tokens": n_tok,
            "e_occ": [round(v, 2) for v in e_occ.tolist()],
            "e_occ_mean": round(e_occ.mean().item(), 2),
            "e_occ_min": round(e_occ.min().item(), 2),
            "r_route": [round(v, 2) for v in r_route.tolist()],
            "r_route_mean": round(r_route.mean().item(), 2),
            "gate_entropy_mean": round(entropy.mean().item(), 4),
            "churn": None if churn is None else [round(v, 4) for v in churn],
            "churn_mean": None if churn is None else round(sum(churn) / len(churn), 4),
        }
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self.jsonl_path.open("a") as f:
            f.write(json.dumps(line) + "\n")
        if artifact_dir is not None:
            art = Path(artifact_dir)
            art.mkdir(parents=True, exist_ok=True)
            from safetensors.torch import save_file

            save_file(
                {"mass_by_stratum": mass_by_stratum.cpu().contiguous()},
                str(art / "occupancy_by_stratum.safetensors"),
                metadata={"strata": json.dumps(strata), "step": str(step)},
            )
        return line
