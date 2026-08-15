"""Per-source held-out evaluation (stage 8; brief §10, plan §6).

Per-sequence mean CE over held-out shards, per source — sequence-level outputs feed
the bootstrap comparator and the worst-decile slicing. Dominant-expert capture tags
each sequence with the modal top-1 expert across layers (the plan's tail-metric key;
the aggregation choice — top-1 selections pooled over all layers, mode per
sequence — is recorded in DECISIONS #41).
"""

from __future__ import annotations

import torch

from cambia.config import CambiaConfig

__all__ = [
    "build_eval_model",
    "per_sequence_ce",
    "per_source_heldout",
    "worst_decile_by_expert",
]


def build_eval_model(cfg: CambiaConfig, delta_path: str | None = None):
    """Trunk + wrap (+ delta). Zero-A wrap without a delta — the frozen baseline
    with routing running, which the zero-A eval identity requires."""
    from cambia.modeling_cambia import apply_kernel_backend, cambiafy, load_delta
    from cambia.router import router_factory_from_config
    from cambia.trunk import apply_memory_budget, load_trunk

    apply_memory_budget(cfg.run.mps_memory_fraction)
    model = load_trunk(cfg, device="mps")
    wrapped = cambiafy(model, cfg, router_factory=router_factory_from_config(cfg))
    apply_kernel_backend(wrapped, cfg.run.kernel_backend)
    if delta_path is not None:
        load_delta(model, delta_path)
    return model, wrapped


@torch.no_grad()
def per_sequence_ce(
    model,
    seqs: torch.Tensor,
    softcap: float | None,
    batch_seqs: int = 1,
    chunk_tokens: int = 1024,
    wrapped: list | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mean CE per packed row [n, L+1] -> [n] fp32 (CPU), via the chunked loss path.

    With `wrapped` given, also returns each sequence's dominant expert [n] (modal
    top-1 selection pooled across layers and positions).
    """
    from cambia.losses import chunked_lm_losses
    from cambia.trunk import _text_config

    device = next(model.parameters()).device
    d = _text_config(model.config).hidden_size
    losses = []
    dominants = [] if wrapped is not None else None
    if wrapped is not None:
        for w in wrapped:
            w.capture_routing = True
    try:
        for lo in range(0, seqs.shape[0], batch_seqs):
            rows = seqs[lo : lo + batch_seqs].to(device)
            hidden = model.model(rows[:, :-1], use_cache=False).last_hidden_state
            for b in range(rows.shape[0]):
                targets = rows[b, 1:].reshape(-1)
                mask = torch.ones_like(targets, dtype=torch.bool)
                out = chunked_lm_losses(
                    hidden[b].reshape(-1, d),
                    model.lm_head.weight,
                    targets,
                    mask,
                    softcap=softcap,
                    chunk_tokens=chunk_tokens,
                )
                losses.append(out["ce"].item())
            if wrapped is not None:
                top1 = torch.stack(
                    [w.last_routing[0][..., 0] for w in wrapped], dim=0
                )  # [L_layers, b, T]
                for b in range(rows.shape[0]):
                    flat = top1[:, b].reshape(-1)
                    dominants.append(int(torch.bincount(flat).argmax().item()))
    finally:
        if wrapped is not None:
            for w in wrapped:
                w.capture_routing = False
    dom = torch.tensor(dominants) if dominants is not None else None
    return torch.tensor(losses), dom


def per_source_heldout(
    model,
    cfg: CambiaConfig,
    seqs_per_source: int = 32,
    wrapped: list | None = None,
    sources: list[str] | None = None,
) -> dict[str, dict]:
    """Stream held-out shards per source, evaluate, return per-seq losses (+tags)."""
    import json
    from pathlib import Path

    from cambia.data import (
        load_revisions,
        load_tokenizer,
        pack_stream,
        stream_documents,
        tokenize_raw_document,
    )
    from cambia.trunk import _text_config

    heldout = json.loads(Path(cfg.data.heldout_manifest).read_text())
    revisions = load_revisions()
    tokenizer = load_tokenizer(cfg)
    softcap = getattr(_text_config(model.config), "final_logit_softcapping", None)
    out: dict[str, dict] = {}
    for repo, entry in heldout["sources"].items():
        if sources is not None and repo not in sources:
            continue
        docs = (
            tokenize_raw_document(ex.get("text") or "", tokenizer, repo)
            for ex in stream_documents(
                repo, revisions["datasets"][repo], files=entry["files"][:1], columns=["text"]
            )
        )
        rows = []
        for seq in pack_stream(docs, cfg.data.seq_len):
            rows.append(seq.input_ids)
            if len(rows) >= seqs_per_source:
                break
        seqs = torch.tensor(rows, dtype=torch.int64)
        losses, dom = per_sequence_ce(model, seqs, softcap, wrapped=wrapped)
        out[repo] = {
            "seq_losses": losses.tolist(),
            "mean": round(losses.mean().item(), 4),
            "n": len(rows),
        }
        if dom is not None:
            out[repo]["dominant_expert"] = dom.tolist()
    return out


def worst_decile_by_expert(
    seq_losses: torch.Tensor, dominant: torch.Tensor, min_group: int = 4
) -> dict:
    """Group sequences by dominant expert; report the worst decile of group means
    vs the overall mean (plan §6 tail metric — no severe collapse permitted)."""
    groups: dict[int, list[float]] = {}
    for loss, e in zip(seq_losses.tolist(), dominant.tolist(), strict=True):
        groups.setdefault(e, []).append(loss)
    means = {e: sum(v) / len(v) for e, v in groups.items() if len(v) >= min_group}
    if not means:
        return {"groups": 0, "note": f"no expert group reached min_group={min_group}"}
    ordered = sorted(means.items(), key=lambda kv: -kv[1])
    n_decile = max(1, len(ordered) // 10)
    worst = ordered[:n_decile]
    overall = seq_losses.mean().item()
    return {
        "groups": len(ordered),
        "overall_mean": round(overall, 4),
        "worst_decile": [{"expert": e, "mean": round(m, 4), "n": len(groups[e])} for e, m in worst],
        "worst_over_overall": round(worst[0][1] / max(overall, 1e-9), 3),
    }
