"""Training losses (build-order stage 5; plan §4.1, brief §6, amendments).

L = lambda_kd * KD + (1 - lambda_kd) * CE + alpha_lb * L_balance + alpha_z * L_z

- KD (top-k, tail_mode="renormalize"): teacher top-K logit VALUES softmaxed at
  temperature T — the renormalization to sum-1 is built into that softmax; the
  student side is the FULL-VOCAB log-softmax gathered at the K indices (brief §6;
  the un-renormalized student side is deliberate — KD pulls mass onto the teacher's
  support). KD applies to ALL positions (amendment 2 §3.2). Scaled by T^2 (standard
  gradient-scale convention; T=1 pinned so it is a no-op today). The same
  (values, indices) contract serves the cache path, the online resident teacher,
  and the cache-vs-live agreement check — one comparison (amendment §4).
  tail_mode="tail" needs the teacher's cached logsumexp and is pinned out until the
  cache format lands (stage 6).
- CE: over positions selected by an explicit mask — assistant tokens on chat rows,
  every token on raw rows (the collator builds the mask; amendment 2 §3.2).
- Logits discipline (amendment 1 §4): student logits are computed from final hidden
  states in <=2048-token chunks under torch.utils.checkpoint — the full
  [tokens, 262144] tensor is never materialized, forward or backward. The chunk
  path replicates Gemma4ForCausalLM exactly: lm_head then cap * tanh(logits/cap).
- Balance (brief §4): Switch-style aux over the c*c-candidate softmax
  (off-candidate probability treated as zero — a documented bias), reorganized
  token-wise as gather(f, candidate_ids) . probs so no float scatter is needed
  (MPS float atomics are nondeterministic, DECISIONS #33d); plus per-sub-key-space
  terms over the full n1/n2 softmaxes. f (selection frequencies) is detached, as in
  Switch. z-loss: mean logsumexp^2 of the candidate logits.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

__all__ = [
    "balance_and_z_losses",
    "chunked_lm_losses",
    "extract_topk",
    "teacher_topk_agreement",
]


def extract_topk(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher top-k (values, indices) — the KD contract shared by the cache
    builder, the online resident teacher, and the agreement check."""
    vals, idx = logits.float().topk(k, dim=-1)
    return vals, idx.to(torch.int32)


def teacher_topk_agreement(
    vals_a: torch.Tensor,
    idx_a: torch.Tensor,
    vals_b: torch.Tensor,
    idx_b: torch.Tensor,
    atol: float = 5e-2,
) -> dict:
    """Cache-vs-live agreement (brief §6 / amendment §4 'one comparison'):
    index-set overlap per position and max value gap on the intersection."""

    match = (idx_a.unsqueeze(-1) == idx_b.unsqueeze(-2)).any(-1)  # a-entries found in b
    overlap = match.float().mean().item()
    val_gap = (vals_a - vals_b).abs().max().item() if torch.equal(idx_a, idx_b) else float("nan")
    return {
        "index_overlap": overlap,
        "max_value_gap_if_aligned": val_gap,
        "agrees": overlap > 0.99 and (val_gap != val_gap or val_gap < atol),
    }


def _softcap(logits: torch.Tensor, cap: float | None) -> torch.Tensor:
    if cap is None:
        return logits
    return torch.tanh(logits / cap) * cap  # exact Gemma4ForCausalLM order


def _chunk_losses(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    ce_mask: torch.Tensor,
    teacher_vals: torch.Tensor | None,
    teacher_idx: torch.Tensor | None,
    softcap: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """One chunk -> stacked [ce_sum, ce_count, kd_sum, kd_count] (fp32)."""
    cap = float(softcap.item()) if softcap.numel() else None
    logits = _softcap(hidden @ lm_head_weight.T, cap).float()
    ce_rows = ce_mask.nonzero(as_tuple=True)[0]
    if ce_rows.numel() > 0:
        ce_sum = F.cross_entropy(logits[ce_rows], targets[ce_rows], reduction="sum")
    else:
        ce_sum = logits.sum() * 0.0
    ce_count = ce_mask.sum().to(torch.float32)
    if teacher_vals is not None:
        t = temperature
        p = torch.softmax(teacher_vals / t, dim=-1)  # renormalize: built into softmax
        logq = torch.log_softmax(logits / t, dim=-1)
        logq_k = logq.gather(-1, teacher_idx.to(torch.int64))
        kl = (p * (torch.log(p.clamp_min(1e-30)) - logq_k)).sum(-1)  # KD on ALL rows
        kd_sum = kl.sum() * (t * t)
        kd_count = torch.tensor(float(kl.numel()), device=hidden.device)
    else:
        kd_sum = logits.sum() * 0.0
        kd_count = torch.tensor(0.0, device=hidden.device)
    return torch.stack([ce_sum, ce_count, kd_sum, kd_count])


def chunked_lm_losses(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    ce_mask: torch.Tensor,
    teacher_vals: torch.Tensor | None = None,
    teacher_idx: torch.Tensor | None = None,
    softcap: float | None = 30.0,
    temperature: float = 1.0,
    tail_mode: str = "renormalize",
    chunk_tokens: int = 1024,
) -> dict[str, torch.Tensor]:
    """Mean CE (masked rows) and mean KD (all rows) from final hidden states.

    hidden [N, d] (flattened, ALREADY aligned to targets — the collator shifts);
    targets [N] int64; ce_mask [N] bool; teacher_vals/idx [N, K] or None.
    Each chunk runs under torch.utils.checkpoint: logits are recomputed in backward,
    so the live set never holds more than one chunk of the vocab dimension.
    """
    if tail_mode != "renormalize":
        raise NotImplementedError(
            "tail_mode='tail' needs the teacher's cached logsumexp; pinned out until "
            "the cache format lands (stage 6, DECISIONS #17)"
        )
    n = hidden.shape[0]
    device = hidden.device
    cap_t = (
        torch.tensor(softcap, device=device)
        if softcap is not None
        else torch.empty(0, device=device)
    )
    temp_t = torch.tensor(temperature, device=device)
    acc = torch.zeros(4, device=device)
    for lo in range(0, n, chunk_tokens):
        sl = slice(lo, min(lo + chunk_tokens, n))
        acc = acc + checkpoint(
            _chunk_losses,
            hidden[sl],
            lm_head_weight,
            targets[sl],
            ce_mask[sl],
            None if teacher_vals is None else teacher_vals[sl],
            None if teacher_idx is None else teacher_idx[sl],
            cap_t,
            temp_t,
            use_reentrant=False,
        )
    ce = acc[0] / acc[1].clamp_min(1.0)
    kd = acc[2] / acc[3].clamp_min(1.0)
    return {"ce": ce, "kd": kd, "ce_tokens": acc[1].detach(), "kd_tokens": acc[3].detach()}


def balance_and_z_losses(
    aux: dict[str, torch.Tensor],
    num_experts: int,
    n1: int,
    n2: int,
    top_k: int,
    candidate_top_k: int,
) -> dict[str, torch.Tensor]:
    """Router balance + z losses for one layer from ProductKeyRouter aux outputs.

    Switch-style over the candidate softmax: L = E * sum_e f_e P_e, computed
    token-wise as E * mean_t sum_j f[cand_id(t,j)] * prob(t,j) — gather instead of
    float scatter (deterministic on MPS). f_e = selection frequency (detached).
    Per-sub-key-space terms are the same discipline over the FULL n1/n2 softmaxes.
    """
    cand = aux["candidates"].reshape(-1, candidate_top_k * candidate_top_k)  # [N, c*c]
    s1 = aux["s1"].reshape(-1, n1)
    s2 = aux["s2"].reshape(-1, n2)
    sel = aux["selected_idx"].reshape(-1, aux["selected_idx"].shape[-1])  # [N, k]
    n_tokens = sel.shape[0]

    # Candidate grid expert ids, [N, c*c]: rebuild from the per-space top-c indices.
    i1 = aux["cand_i1"].reshape(-1, candidate_top_k)
    i2 = aux["cand_i2"].reshape(-1, candidate_top_k)
    cand_ids = (i1.unsqueeze(-1) * n2 + i2.unsqueeze(-2)).flatten(-2)  # [N, c*c]

    f = torch.bincount(sel.reshape(-1), minlength=num_experts).float()
    f = (f / (n_tokens * top_k)).detach()  # selection frequency, detached (Switch)
    probs = torch.softmax(cand, dim=-1)  # off-candidate prob treated as zero (bias)
    lb_cand = (
        num_experts * (f.gather(0, cand_ids.reshape(-1)).reshape_as(probs) * probs).sum(-1).mean()
    )

    sel_i1 = (sel // n2).reshape(-1)
    sel_i2 = (sel % n2).reshape(-1)
    f1 = (torch.bincount(sel_i1, minlength=n1).float() / sel_i1.numel()).detach()
    f2 = (torch.bincount(sel_i2, minlength=n2).float() / sel_i2.numel()).detach()
    lb_sub = (
        n1 * (f1 * torch.softmax(s1, dim=-1).mean(0)).sum()
        + n2 * (f2 * torch.softmax(s2, dim=-1).mean(0)).sum()
    )

    z = torch.logsumexp(cand, dim=-1).pow(2).mean()
    return {"lb": lb_cand + lb_sub, "z": z, "lb_candidate": lb_cand, "lb_subspace": lb_sub}
