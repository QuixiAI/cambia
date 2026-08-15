"""Stage-6 data-pipeline tests (offline: synthetic docs, no network)."""

import pytest

from cambia.data import (
    PackedSequence,
    TokenizedDoc,
    heldout_files_for,
    interleave,
    pack_stream,
)


def _docs(lengths, source="src", mask_val=None):
    docs = []
    tok = 1
    for n in lengths:
        ids = list(range(tok, tok + n))
        tok += n
        mask = None if mask_val is None else [mask_val] * n
        docs.append(TokenizedDoc(ids=ids, source=source, ce_mask=mask))
    return docs


def test_pack_stream_chunking_and_boundaries():
    seq_len = 8  # width 9
    chunks = list(pack_stream(iter(_docs([5, 7, 3, 10])), seq_len))
    # 25 tokens -> two full width-9 chunks; 7-token remainder dropped (carried, unemitted)
    assert len(chunks) == 2
    assert all(len(c.input_ids) == 9 and len(c.ce_mask) == 9 for c in chunks)
    # concatenation order preserved across chunk boundary
    flat = chunks[0].input_ids + chunks[1].input_ids
    assert flat == list(range(1, 19))
    # doc boundaries: docs start at absolute offsets 0, 5, 12, 15
    assert chunks[0].doc_starts == [0, 5]
    assert chunks[1].doc_starts == [12 - 9, 15 - 9]
    # determinism
    again = list(pack_stream(iter(_docs([5, 7, 3, 10])), seq_len))
    assert [c.input_ids for c in again] == [c.input_ids for c in chunks]


def test_pack_stream_carries_ce_mask():
    docs = _docs([6], mask_val=0) + _docs([12], source="chat", mask_val=1)
    chunks = list(pack_stream(iter(docs), 8))
    assert chunks[0].ce_mask == [0] * 6 + [1] * 3
    assert chunks[1].ce_mask == [1] * 9
    assert chunks[0].sources == ["src", "chat"]


def test_packed_sequence_hash_is_content_hash():
    a = PackedSequence(input_ids=[1, 2, 3], ce_mask=[1, 1, 1])
    b = PackedSequence(input_ids=[1, 2, 3], ce_mask=[0, 0, 0], sources=["x"])
    c = PackedSequence(input_ids=[1, 2, 4], ce_mask=[1, 1, 1])
    assert a.sha256() == b.sha256()  # ids only
    assert a.sha256() != c.sha256()


def _counter(name, n=10**9):
    def factory():
        return ((name, i) for i in range(n))

    return factory


def test_interleave_deterministic_and_weighted():
    from itertools import islice

    factories = {"a": _counter("a"), "b": _counter("b")}
    weights = {"a": 0.99, "b": 0.01}
    run1 = [name for name, _ in islice(interleave(factories, weights, seed=7), 2000)]
    run2 = [name for name, _ in islice(interleave(factories, weights, seed=7), 2000)]
    assert run1 == run2  # plan §3.2 determinism
    frac_b = run1.count("b") / len(run1)
    assert 0.002 < frac_b < 0.03  # ~1%
    run3 = [name for name, _ in islice(interleave(factories, weights, seed=8), 2000)]
    assert run3 != run1


def test_interleave_cycles_supplement_and_ends_on_primary():
    factories = {"primary": _counter("p", n=50), "supp": _counter("s", n=3)}
    weights = {"primary": 0.5, "supp": 0.5}
    out = list(interleave(factories, weights, seed=0, cycle=frozenset({"supp"})))
    supp_items = [item for name, item in out if name == "supp"]
    assert len(supp_items) > 3  # cycled past exhaustion
    primary_items = [item for name, item in out if name == "primary"]
    assert len(primary_items) == 50  # ended exactly when primary ran dry


def test_heldout_exclusion_never_reaches_loader(monkeypatch):
    import cambia.data as data_mod

    listing = [f"data/train-{i:05d}.parquet" for i in range(10)]
    manifest = {"sources": {"org/repo": {"files": listing[-2:], "revision": "abc"}}}
    excl = heldout_files_for(manifest, "org/repo")
    assert excl == frozenset(listing[-2:])
    assert heldout_files_for(manifest, "org/other") == frozenset()

    monkeypatch.setattr(data_mod, "hub_data_files", lambda repo, rev, with_sizes=False: listing)
    seen_urls = {}

    class _FakeDS:
        def __getitem__(self, split):
            return iter(())

    def fake_load_dataset(kind, data_files=None, streaming=None):
        seen_urls["urls"] = data_files["train"]
        return _FakeDS()

    import datasets

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    list(data_mod.stream_documents("org/repo", "abc", exclude=excl))
    assert len(seen_urls["urls"]) == 8
    assert not any(f in url for url in seen_urls["urls"] for f in excl)


def test_exclusion_of_everything_is_loud(monkeypatch):
    import cambia.data as data_mod

    listing = ["a.parquet"]
    monkeypatch.setattr(data_mod, "hub_data_files", lambda repo, rev, with_sizes=False: listing)
    with pytest.raises(ValueError, match="every shard"):
        list(data_mod.stream_documents("org/repo", "abc", exclude=frozenset(listing)))


def test_token_share_interleave_hits_token_targets():
    from itertools import islice

    from cambia.data import token_share_interleave

    def docs_of(length, source, n=10**6):
        def factory():
            return (TokenizedDoc(ids=list(range(length)), source=source) for _ in range(n))

        return factory

    # Long primary docs (100 tokens) vs short supplement docs (5 tokens):
    # doc-level sampling at 1% would under-deliver supplement tokens ~20x.
    factories = {"primary": docs_of(100, "p"), "supp": docs_of(5, "s")}
    out = list(islice(token_share_interleave(factories, {"primary": 0.99, "supp": 0.01}), 3000))
    tokens = {"primary": 0, "supp": 0}
    for name, doc in out:
        tokens[name] += len(doc.ids)
    share = tokens["supp"] / sum(tokens.values())
    assert 0.008 < share < 0.012  # token share ~= 1% despite 20x doc-length skew
    # fully deterministic: no RNG anywhere
    again = list(islice(token_share_interleave(factories, {"primary": 0.99, "supp": 0.01}), 3000))
    assert [n for n, _ in again] == [n for n, _ in out]
