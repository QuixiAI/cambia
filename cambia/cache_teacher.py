"""Teacher-logit cache (build-order stage 6; brief §6 — gates C1; amendment §4/§5).

Per packed sequence, per prediction position (predicting tokens 1..L from prefixes):
top-K teacher logit VALUES (fp16) + INDICES (int32), sharded 1:1 with data shards,
stored as safetensors (zero-copy mmap reads) with the shard's token-id sha256 in the
file metadata. The dataloader join re-hashes its token ids against that metadata —
a mismatch is a hard CacheJoinError, never a warning.

The teacher forward obeys the logits discipline: hidden states -> per-chunk lm_head
GEMM -> softcap -> topk; the full [tokens, 262144] never exists. The same
extract_topk / teacher_topk_agreement contract (losses.py) serves the online
resident teacher and the cache-vs-live validation mode — one comparison.

Under kd.mode=online (the Metal pilot) this module is off the critical path; the
builder + benchmark exist for C1 planning and the CUDA-phase cache default.

CLI:  python -m cambia.cache_teacher benchmark [--config ...] [--seqs N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from cambia.config import CambiaConfig
from cambia.losses import extract_topk, teacher_topk_agreement

__all__ = [
    "CacheJoinError",
    "benchmark_teacher",
    "read_cache_shard",
    "teacher_topk_for_sequences",
    "token_sha256",
    "validate_cache_against_live",
    "verify_join",
    "write_cache_shard",
]


class CacheJoinError(RuntimeError):
    """Cache/token misalignment — hard fail (brief §6)."""


def token_sha256(token_ids: torch.Tensor) -> str:
    # Transfer FIRST, cast on CPU: the int64->int32 cast on MPS is unstable
    # (same int64 misbehavior family as DECISIONS #33c).
    return hashlib.sha256(
        token_ids.detach().to("cpu").to(torch.int32).contiguous().numpy().tobytes()
    ).hexdigest()


@torch.no_grad()
def teacher_topk_for_sequences(
    teacher,
    seqs: torch.Tensor,
    k: int,
    batch_seqs: int = 1,
    chunk_tokens: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher top-k over packed rows [n, L+1] -> values fp16 / indices int32 [n, L, k].

    Position p holds the teacher's prediction for token p+1 — aligned with the
    student loss positions. Logits are produced per <=chunk_tokens chunk.
    """
    n, width = seqs.shape
    length = width - 1
    cap = getattr(teacher.config, "final_logit_softcapping", None)
    w = teacher.lm_head.weight
    vals_out = torch.empty(n, length, k, dtype=torch.float16, device=seqs.device)
    idx_out = torch.empty(n, length, k, dtype=torch.int32, device=seqs.device)
    for lo in range(0, n, batch_seqs):
        rows = slice(lo, min(lo + batch_seqs, n))
        hidden = teacher.model(seqs[rows, :-1], use_cache=False).last_hidden_state
        flat = hidden.reshape(-1, hidden.shape[-1])
        v_parts, i_parts = [], []
        for c in range(0, flat.shape[0], chunk_tokens):
            sl = slice(c, min(c + chunk_tokens, flat.shape[0]))
            logits = flat[sl] @ w.T
            if cap is not None:
                logits = torch.tanh(logits / cap) * cap
            v, i = extract_topk(logits, k)
            v_parts.append(v.to(torch.float16))
            i_parts.append(i)
        vals_out[rows] = torch.cat(v_parts).reshape(-1, length, k)
        idx_out[rows] = torch.cat(i_parts).reshape(-1, length, k)
    return vals_out, idx_out


def write_cache_shard(
    path: str | Path,
    values: torch.Tensor,
    indices: torch.Tensor,
    token_ids: torch.Tensor,
) -> dict[str, str]:
    from safetensors.torch import save_file

    meta = {
        "token_sha256": token_sha256(token_ids),
        "k": str(values.shape[-1]),
        "n_seqs": str(values.shape[0]),
        "alignment": "position p predicts token p+1",
    }
    save_file(
        {"values": values.to("cpu", torch.float16), "indices": indices.to("cpu", torch.int32)},
        str(path),
        metadata=meta,
    )
    return meta


def read_cache_shard(path: str | Path):
    """mmap-backed read; tensors stay on CPU storage until the loader moves slices."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
        return f.get_tensor("values"), f.get_tensor("indices"), meta


def verify_join(meta: dict[str, str], token_ids: torch.Tensor) -> None:
    got = token_sha256(token_ids)
    if meta.get("token_sha256") != got:
        raise CacheJoinError(
            f"cache/token hash mismatch: cache={meta.get('token_sha256', '?')[:16]}… "
            f"tokens={got[:16]}… — the (shard, position) join is broken; hard fail (brief §6)"
        )


@torch.no_grad()
def validate_cache_against_live(
    teacher,
    seqs: torch.Tensor,
    values: torch.Tensor,
    indices: torch.Tensor,
    n_positions: int = 100,
    seed: int = 0,
) -> dict:
    """Recompute random positions with the live teacher; assert cache agreement.

    This IS the online path plus teacher_topk_agreement — the amendment-§4 'one
    comparison' between cache and live.
    """
    torch.manual_seed(seed)
    if seqs.device.type == "mps":
        torch.mps.manual_seed(seed)
    n, length, k = values.shape
    rows = torch.randint(0, n, (n_positions,), device=seqs.device)
    cols = torch.randint(0, length, (n_positions,), device=seqs.device)
    live_vals, live_idx = teacher_topk_for_sequences(teacher, seqs, k)
    picked_live_v = live_vals[rows, cols].float()
    picked_live_i = live_idx[rows, cols]
    picked_cache_v = values[rows.to(values.device), cols.to(values.device)].float()
    picked_cache_i = indices[rows.to(indices.device), cols.to(indices.device)]
    return teacher_topk_agreement(
        picked_cache_v,
        picked_cache_i,
        picked_live_v.to(picked_cache_v.device),
        picked_live_i.to(picked_cache_i.device),
    )


@torch.no_grad()
def benchmark_teacher(teacher, seqs: torch.Tensor, k: int, batch_seqs: int = 1) -> dict:
    """Measured cache-build rate + projected 100BT wall-clock (pilot report line)."""
    teacher_topk_for_sequences(teacher, seqs[:1], k, batch_seqs=batch_seqs)  # warmup
    if seqs.device.type == "mps":
        torch.mps.synchronize()
    t0 = time.time()
    teacher_topk_for_sequences(teacher, seqs, k, batch_seqs=batch_seqs)
    if seqs.device.type == "mps":
        torch.mps.synchronize()
    dt = time.time() - t0
    tokens = seqs.shape[0] * (seqs.shape[1] - 1)
    rate = tokens / dt
    return {
        "tokens": tokens,
        "seconds": round(dt, 2),
        "tokens_per_s": round(rate, 1),
        "projected_100bt_days": round(100e9 / rate / 86400, 1),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Teacher-cache tooling (stage 6).")
    parser.add_argument("command", choices=["benchmark"])
    parser.add_argument("--config", type=Path, default=Path("configs/cambia_primary.yaml"))
    parser.add_argument("--profile", type=Path, default=Path("profiles/metal_pilot.yaml"))
    parser.add_argument("--seqs", type=int, default=8)
    args = parser.parse_args(argv)
    cfg = CambiaConfig.from_yaml(args.config, profile=args.profile)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "mps"
    print(f"loading teacher {cfg.losses.teacher_model} @ {cfg.losses.teacher_revision[:8]} …")
    teacher = AutoModelForCausalLM.from_pretrained(
        cfg.losses.teacher_model, revision=cfg.losses.teacher_revision, dtype=torch.bfloat16
    )
    teacher.eval().requires_grad_(False)
    teacher.to(device)
    tok = AutoTokenizer.from_pretrained(cfg.data.tokenizer, revision=cfg.data.tokenizer_revision)
    text = "The measured cache build rate gates C1 planning. " * 400
    ids = tok(text, return_tensors="pt").input_ids[0, : cfg.data.seq_len + 1]
    seqs = ids.unsqueeze(0).repeat(args.seqs, 1).to(device)
    stats = benchmark_teacher(teacher, seqs, k=cfg.losses.kd_top_k)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
