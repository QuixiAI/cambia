"""Stage-4 router unit tests (brief §11.4): product-key correctness vs brute force,
balance sanity, determinism, gates, k-means init, freeze schedule. All on mps."""

import torch

from cambia.router import (
    DenseRouter,
    HashRouter,
    ProductKeyRouter,
    kmeans_,
    kmeans_init_keys_,
)
from tests.conftest import requires_mps


def _mk_pk(device, seed=0, **kw):
    torch.manual_seed(seed)
    torch.mps.manual_seed(seed)
    defaults = dict(
        d_model=64,
        num_experts=2048,
        top_k=8,
        sub_keys=(32, 64),
        query_dim=256,
        candidate_top_k=8,
    )
    defaults.update(kw)
    return ProductKeyRouter(**defaults, device=device)


def _brute_force(router, x):
    """Exact top-k over all E = n1*n2 experts, same score arithmetic."""
    q = router.w_q(x.float())
    if router.bn is not None:
        q = router.bn(q.reshape(-1, q.shape[-1])).view(q.shape)
    q1, q2 = q.split(router.half, dim=-1)
    s1 = q1 @ router.k1.T
    s2 = q2 @ router.k2.T
    full = (s1.unsqueeze(-1) + s2.unsqueeze(-2)).flatten(-2)  # [..., E], id = i*n2+j
    v, i = full.topk(router.top_k, dim=-1)
    return v, i


@requires_mps
def test_pk_selection_matches_brute_force_top8_of_2048(mps_guard):
    """With candidate_top_k >= top_k the product-key selection is EXACT: the true
    top-k of a separable sum has both halves in their per-space top-k, so the c*c
    candidate grid provably contains it. Equality, not approximation."""
    device = mps_guard
    router = _mk_pk(device).eval()
    x = torch.randn(4, 33, 64, device=device)
    idx, gates = router(x)
    bf_scores, bf_idx = _brute_force(router, x)
    router.capture_aux = True
    router(x)
    sel_scores = router.last_aux["selected_scores"]
    assert torch.equal(idx, bf_idx), "selected experts differ from brute force"
    assert torch.equal(sel_scores, bf_scores), "selected scores differ from brute force"
    assert torch.equal(torch.softmax(bf_scores, dim=-1), gates)


@requires_mps
def test_pk_approximate_when_c_below_k(mps_guard):
    """c < k (the nr16x8 arm's regime) is genuinely approximate: selection is still
    sorted and drawn from the candidate grid, but exactness is not guaranteed."""
    device = mps_guard
    router = _mk_pk(device, num_experts=16, sub_keys=(4, 4), top_k=4, candidate_top_k=2)
    x = torch.randn(2, 9, 64, device=device)
    idx, gates = router(x)
    assert idx.shape[-1] == 4 and idx.max() < 16
    router.capture_aux = True
    router(x)
    v = router.last_aux["selected_scores"]
    assert bool((v.diff(dim=-1) <= 0).all())  # sorted descending


@requires_mps
def test_pk_gates_softmax_and_sigmoid_norm(mps_guard):
    device = mps_guard
    x = torch.randn(3, 7, 64, device=device)
    for gate_norm in ["softmax", "sigmoid_norm"]:
        router = _mk_pk(device, gate_norm=gate_norm)
        idx, gates = router(x)
        assert gates.dtype == torch.float32  # router-dtype invariant (DECISIONS #33)
        sums = gates.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6)
        assert bool((gates > 0).all())


@requires_mps
def test_pk_deterministic_construction_and_routing(mps_guard):
    device = mps_guard
    r1 = _mk_pk(device, seed=5)
    r2 = _mk_pk(device, seed=5)
    for p1, p2 in zip(r1.parameters(), r2.parameters(), strict=True):
        assert torch.equal(p1, p2)
    x = torch.randn(2, 11, 64, device=device)
    idx_a, g_a = r1(x)
    idx_b, g_b = r1(x)
    assert torch.equal(idx_a, idx_b) and torch.equal(g_a, g_b)


@requires_mps
def test_pk_batchnorm_gate(mps_guard):
    device = mps_guard
    plain = _mk_pk(device, seed=3)
    bn = _mk_pk(device, seed=3, query_batchnorm=True)
    extra = sum(p.numel() for p in bn.parameters()) - sum(p.numel() for p in plain.parameters())
    assert extra == 2 * 256  # affine pair only; running stats are buffers
    x = torch.randn(2, 17, 64, device=device)
    for mode in [bn.train(), bn.eval()]:
        idx, gates = mode(x)
        assert idx.shape == (2, 17, 8)


@requires_mps
def test_pk_freeze_unfreeze(mps_guard):
    router = _mk_pk(mps_guard)
    assert all(p.requires_grad for p in router.parameters())
    router.freeze_()
    assert all(not p.requires_grad for p in router.parameters())
    router.unfreeze_()
    assert all(p.requires_grad for p in router.parameters())


@requires_mps
def test_hash_router_balance_distinct_deterministic(mps_guard):
    device = mps_guard
    router = HashRouter(num_experts=64, top_k=8, seed=1)
    x = torch.randn(4096, 32, device=device)
    idx, gates = router(x)
    assert torch.equal(idx, router(x)[0])  # deterministic
    assert gates.dtype == torch.float32
    assert torch.equal(gates, torch.full_like(gates, 1 / 8))
    # per-token distinctness
    sorted_idx = idx.sort(dim=-1).values
    assert bool((sorted_idx.diff(dim=-1) > 0).all())
    # marginal balance: no expert dominates
    counts = torch.bincount(idx.reshape(-1), minlength=64).float()
    assert (counts.max() / counts.mean()).item() < 4.0


@requires_mps
def test_dense_router(mps_guard):
    x = torch.randn(2, 5, 16, device=mps_guard)
    idx, gates = DenseRouter()(x)
    assert torch.equal(idx, torch.zeros(2, 5, 1, dtype=torch.int64, device=x.device))
    assert gates.dtype == torch.float32 and bool((gates == 1.0).all())


@requires_mps
def test_kmeans_recovers_clusters(mps_guard):
    device = mps_guard
    torch.manual_seed(0)
    torch.mps.manual_seed(0)
    true = torch.tensor([[8.0, 0.0], [-8.0, 0.0], [0.0, 8.0]], device=device)
    points = true.repeat_interleave(200, dim=0) + 0.3 * torch.randn(600, 2, device=device)
    centers = kmeans_(points, 3, iters=30, seed=0)
    assert torch.equal(centers, kmeans_(points, 3, iters=30, seed=0))  # deterministic
    d = torch.cdist(true.float(), centers).min(dim=-1).values
    assert d.max().item() < 0.5  # every true center recovered


@requires_mps
def test_kmeans_init_keys(mps_guard):
    device = mps_guard
    router = _mk_pk(device, num_experts=16, sub_keys=(4, 4), top_k=4, candidate_top_k=4)
    before = router.k1.clone()
    hidden = torch.randn(512, 64, device=device)
    kmeans_init_keys_(router, hidden, iters=10, seed=0)
    assert router.k1.shape == before.shape
    assert not torch.equal(router.k1, before)
    idx, gates = router(torch.randn(2, 6, 64, device=device))
    assert idx.max() < 16
