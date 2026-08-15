"""Stage-6 teacher-cache tests: build/write/read round-trip, hard-fail join,
cache-vs-live agreement — tiny Gemma as the teacher, on mps."""

import pytest
import torch

from cambia.cache_teacher import (
    CacheJoinError,
    read_cache_shard,
    teacher_topk_for_sequences,
    validate_cache_against_live,
    verify_join,
    write_cache_shard,
)
from tests.conftest import requires_mps
from tests.test_model_wrap import _tiny_gemma

K = 8


def _setup(device):
    teacher = _tiny_gemma(device)
    torch.manual_seed(3)
    torch.mps.manual_seed(3)
    seqs = torch.randint(0, 160, (3, 17), device=device)
    return teacher, seqs


@requires_mps
def test_cache_round_trip_and_alignment(tmp_path):
    device = torch.device("mps")
    teacher, seqs = _setup(device)
    vals, idx = teacher_topk_for_sequences(teacher, seqs, K, chunk_tokens=7)
    assert vals.shape == (3, 16, K) and vals.dtype == torch.float16
    assert idx.shape == (3, 16, K) and idx.dtype == torch.int32
    # Alignment convention: position p holds top-k for predicting token p+1 —
    # recompute position (1, 5) independently from the full model logits.
    with torch.no_grad():
        logits = teacher(seqs[1:2, :-1]).logits[0, 5].float()
    want_v, want_i = logits.topk(K)
    assert torch.equal(idx[1, 5].to(torch.int64), want_i)
    assert torch.allclose(vals[1, 5].float(), want_v, atol=1e-2)  # fp16 storage

    path = tmp_path / "cache_00000.safetensors"
    meta = write_cache_shard(path, vals, idx, seqs)
    rv, ri, rmeta = read_cache_shard(path)
    assert torch.equal(rv, vals.cpu()) and torch.equal(ri, idx.cpu())
    assert rmeta["k"] == str(K) and rmeta["token_sha256"] == meta["token_sha256"]


@requires_mps
def test_join_hard_fails_on_mismatch(tmp_path):
    device = torch.device("mps")
    teacher, seqs = _setup(device)
    vals, idx = teacher_topk_for_sequences(teacher, seqs, K)
    path = tmp_path / "cache.safetensors"
    write_cache_shard(path, vals, idx, seqs)
    _, _, meta = read_cache_shard(path)
    verify_join(meta, seqs)  # correct ids pass
    tampered = seqs.clone()
    tampered[0, 0] += 1
    with pytest.raises(CacheJoinError, match="hard fail"):
        verify_join(meta, tampered)


@requires_mps
def test_chunk_size_invariance():
    device = torch.device("mps")
    teacher, seqs = _setup(device)
    v1, i1 = teacher_topk_for_sequences(teacher, seqs, K, chunk_tokens=5)
    v2, i2 = teacher_topk_for_sequences(teacher, seqs, K, chunk_tokens=4096)
    assert torch.allclose(v1.float(), v2.float(), atol=1e-2)
    overlap = (i1.unsqueeze(-1) == i2.unsqueeze(-2)).any(-1).float().mean().item()
    assert overlap > 0.999


@requires_mps
def test_validate_cache_against_live():
    device = torch.device("mps")
    teacher, seqs = _setup(device)
    vals, idx = teacher_topk_for_sequences(teacher, seqs, K)
    good = validate_cache_against_live(teacher, seqs, vals, idx, n_positions=50)
    assert good["agrees"], good
    stale = validate_cache_against_live(teacher, seqs, vals + 1.0, idx, n_positions=50)
    assert not stale["agrees"]
