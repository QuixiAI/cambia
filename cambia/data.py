"""Data pipeline (build-order stage 6; brief §7, plan §3, amendment 2 §3).

Streaming `datasets` over the plan §3.1 repos at the commit hashes pinned in
configs/manifests/revisions.json; pinned Gemma tokenizer; concat-and-chunk packing
to seq_len + 1 (one extra token so the trainer shifts inputs/targets inside each
packed row) with document boundaries recorded; deterministic seeded interleave of
primary / QuixiMath / instruct (instruct dataset is an OPEN USER PIN — the machinery
is live, the fraction ships 0.0).

Chat rows are rendered with the real Gemma-4 template (markers `<|turn>role\\n` ...
`<turn|>`; `enable_thinking` defaults FALSE in the template itself — phase-1 pin).
The template has no `{% generation %}` support, so the assistant CE mask comes from
char-span matching on the rendered text mapped through fast-tokenizer offsets; the
closing `<turn|>` is included in the mask so the model learns to end its turn.
Rendered text containing thinking markers is a hard error.

Held-out shards are excluded by manifest at the file level (streaming loads the
explicit complement file list). The probe set is format-stratified (chat stratum
reserved pending the instruct pin) and drawn from HELD-OUT shards, pinned by a hash
manifest. Tokenization/streaming run on host CPU by necessity; the platform
contract's MPS-only rule governs model compute (DECISIONS #35).

CLI:  python -m cambia.data audit|heldout|probe [--config configs/cambia_primary.yaml]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cambia.config import CambiaConfig

__all__ = [
    "PackedSequence",
    "TokenizedDoc",
    "build_heldout_manifest",
    "build_probe_manifest",
    "data_audit",
    "format_chat_document",
    "hub_data_files",
    "interleave",
    "load_revisions",
    "load_tokenizer",
    "pack_stream",
    "stream_documents",
    "tokenize_raw_document",
]

# Multi-config repos: the plan names QuixiMath's 1BT corpus; its hub listing spans
# all config dirs, so file operations filter to the pinned config's subtree
# (recorded in revisions.json "dataset_configs").
DATASET_PREFIXES = {"QuixiAI/QuixiMath-1B": "1B_tokens/"}

ASSISTANT_OPEN = "<|turn>model\n"
TURN_CLOSE = "<turn|>"
THINK_MARKERS = ("<|think|>", "<|channel>thought")

REVISIONS_PATH = Path("configs/manifests/revisions.json")


def load_revisions(path: str | Path = REVISIONS_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def load_tokenizer(cfg: CambiaConfig):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg.data.tokenizer, revision=cfg.data.tokenizer_revision)


@dataclass
class TokenizedDoc:
    ids: list[int]
    source: str
    ce_mask: list[int] | None = None  # 1 = CE counts; None = raw row (all ones)


@dataclass
class PackedSequence:
    input_ids: list[int]  # seq_len + 1
    ce_mask: list[int]  # aligned with input_ids; trainer shifts both
    doc_starts: list[int] = field(default_factory=list)  # in-chunk offsets of doc starts
    sources: list[str] = field(default_factory=list)  # source per doc_start entry

    def sha256(self) -> str:
        import numpy as np

        return hashlib.sha256(np.asarray(self.input_ids, dtype=np.int32).tobytes()).hexdigest()


def tokenize_raw_document(text: str, tokenizer, source: str) -> TokenizedDoc:
    """BOS + content + EOS (concat-and-chunk separator scheme, recorded).

    The -it tokenizer ships add_bos_token=False (the chat template inserts <bos>
    textually), so BOS is prepended explicitly here to mirror pretraining format.
    """
    ids = tokenizer(text, add_special_tokens=True).input_ids
    if not ids or ids[0] != tokenizer.bos_token_id:
        ids.insert(0, tokenizer.bos_token_id)
    ids.append(tokenizer.eos_token_id)
    return TokenizedDoc(ids=ids, source=source)


def format_chat_document(messages: list[dict], tokenizer, source: str = "instruct") -> TokenizedDoc:
    """Gemma-4 chat-templated row with the assistant-token CE mask (amendment 2 §3.2).

    Thinking stays off: the template defaults enable_thinking=false; any thinking
    marker in the rendered text is a hard error (phase-1 pin, amendment 2 §3.4).
    """
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    for marker in THINK_MARKERS:
        if marker in text:
            raise ValueError(
                f"thinking marker {marker!r} in a phase-1 stream row (amendment 2 §3.4)"
            )
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    spans = []
    pos = 0
    while True:
        o = text.find(ASSISTANT_OPEN, pos)
        if o == -1:
            break
        start = o + len(ASSISTANT_OPEN)
        close = text.find(TURN_CLOSE, start)
        end = (close + len(TURN_CLOSE)) if close != -1 else len(text)
        spans.append((start, end))  # includes the closing <turn|>: learn to stop
        pos = end
    mask = [1 if b > a and any(s <= a and b <= e for s, e in spans) else 0 for a, b in offsets]
    return TokenizedDoc(ids=list(ids), source=source, ce_mask=mask)


def pack_stream(docs: Iterator[TokenizedDoc], seq_len: int) -> Iterator[PackedSequence]:
    """Concat-and-chunk to seq_len + 1, remainder carried; boundaries recorded."""
    width = seq_len + 1
    buf_ids: list[int] = []
    buf_mask: list[int] = []
    marks: list[tuple[int, str]] = []  # (absolute buffer offset of doc start, source)
    for doc in docs:
        marks.append((len(buf_ids), doc.source))
        buf_ids.extend(doc.ids)
        buf_mask.extend(doc.ce_mask if doc.ce_mask is not None else [1] * len(doc.ids))
        while len(buf_ids) >= width:
            in_chunk = [(o, s) for o, s in marks if o < width]
            yield PackedSequence(
                input_ids=buf_ids[:width],
                ce_mask=buf_mask[:width],
                doc_starts=[o for o, _ in in_chunk],
                sources=[s for _, s in in_chunk],
            )
            buf_ids = buf_ids[width:]
            buf_mask = buf_mask[width:]
            marks = [(o - width, s) for o, s in marks if o >= width]


def interleave(
    stream_factories: dict[str, Callable[[], Iterator[Any]]],
    weights: dict[str, float],
    seed: int,
    cycle: frozenset[str] = frozenset(),
) -> Iterator[tuple[str, Any]]:
    """Deterministic seeded mixture of named streams (plan §3.2 determinism).

    Streams in `cycle` restart on exhaustion (the ~1-epoch supplement); exhaustion
    of any other stream ends the mixture.
    """
    import numpy as np

    names = sorted(n for n in weights if weights[n] > 0)
    probs = np.asarray([weights[n] for n in names], dtype=np.float64)
    probs = probs / probs.sum()
    rng = np.random.default_rng(seed)
    iters = {n: iter(stream_factories[n]()) for n in names}
    while True:
        name = names[int(rng.choice(len(names), p=probs))]
        try:
            item = next(iters[name])
        except StopIteration:
            if name in cycle:
                iters[name] = iter(stream_factories[name]())
                item = next(iters[name])
            else:
                return
        yield name, item


def hub_data_files(repo: str, revision: str, with_sizes: bool = False):
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(repo, revision=revision, files_metadata=with_sizes)
    exts = (".parquet", ".jsonl", ".json.gz", ".arrow")
    prefix = DATASET_PREFIXES.get(repo, "")
    files = [
        s for s in info.siblings if s.rfilename.endswith(exts) and s.rfilename.startswith(prefix)
    ]
    files.sort(key=lambda s: s.rfilename)
    if with_sizes:
        return [(s.rfilename, s.size or 0) for s in files]
    return [s.rfilename for s in files]


def stream_documents(
    repo: str,
    revision: str,
    files: list[str] | None = None,
    exclude: frozenset[str] = frozenset(),
    columns: list[str] | None = None,
) -> Iterator[dict]:
    """Streaming iterator over a hub dataset at a pinned revision.

    `files` selects an explicit shard list (e.g. a held-out shard for the probe
    set); `exclude` loads the complement of the exclusion set — held-out shards can
    never leak into training by construction, because the loader never even sees
    their URLs.
    """
    from datasets import load_dataset

    if files is None and exclude:
        files = [f for f in hub_data_files(repo, revision) if f not in exclude]
        if not files:
            raise ValueError(f"{repo}: exclusion removed every shard")
    if files is None:
        files = hub_data_files(repo, revision)  # uniform path: per-file schemas only
    if files is not None:
        urls = [f"hf://datasets/{repo}@{revision}/{f}" for f in files]
        # columns pruning: the finepdfs repos carry heterogeneous extra columns
        # across shards that break schema casting (audit finding, DECISIONS #35g);
        # selecting only what we read makes every shard cast-compatible.
        kwargs = {"columns": columns} if columns else {}
        ds = load_dataset("parquet", data_files={"train": urls}, streaming=True, **kwargs)["train"]
    yield from ds


def heldout_files_for(manifest: dict, repo: str) -> frozenset[str]:
    entry = manifest.get("sources", {}).get(repo)
    return frozenset(entry["files"]) if entry else frozenset()


# ---------------------------------------------------------------- manifests


# Measured by the 2026-08-14 audit (report/data_audit_2026-08-14.log); math text is
# far denser in tokens per byte than web prose.
MEASURED_BYTES_PER_TOKEN = {"QuixiAI/QuixiMath-1B": 1.76}
DEFAULT_BYTES_PER_TOKEN = 4.4


def build_heldout_manifest(
    out_path: str | Path,
    revisions_path: str | Path = REVISIONS_PATH,
    target_tokens_per_source: float = 200e6,
    bytes_per_token_estimate: float | None = None,
) -> dict:
    """Fixed held-out shards per source (plan §3.2): the TRAILING files of each
    repo's sorted listing, chosen until the size heuristic clears ~200M tokens.

    The bytes/token heuristic is provisional; the audit measures the real ratio and
    C1 refines est_tokens — the FILE SET, once committed, never changes.
    """
    revisions = load_revisions(revisions_path)
    sources = {}
    for repo, sha in revisions["datasets"].items():
        ratio = bytes_per_token_estimate or MEASURED_BYTES_PER_TOKEN.get(
            repo, DEFAULT_BYTES_PER_TOKEN
        )
        files = hub_data_files(repo, sha, with_sizes=True)
        picked, est_bytes = [], 0
        for name, size in reversed(files):
            picked.append(name)
            est_bytes += size
            if est_bytes / ratio >= target_tokens_per_source:
                break
        sources[repo] = {
            "revision": sha,
            "files": sorted(picked),
            "est_bytes": est_bytes,
            "bytes_per_token": ratio,
            "est_tokens": int(est_bytes / ratio),
            "total_files": len(files),
        }
    manifest = {
        "note": "held-out forever (plan §3.2); file sets are frozen, estimates are not",
        "sources": sources,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=1))
    return manifest


def build_probe_manifest(
    cfg: CambiaConfig,
    out_path: str | Path,
    heldout_manifest_path: str | Path | None = None,
    n_total: int = 4096,
) -> dict:
    """Format-stratified probe set (plan §3.2, amendment 2 / P-1 instrument).

    Strata: the five reserve sources + QuixiMath, drawn from HELD-OUT shards and
    packed at seq_len; the chat stratum's quota is RESERVED pending the instruct
    dataset pin (amendment 2 §3.1). Committed as a hash manifest — sequences are
    regenerated deterministically from (files, order) and verified by hash.
    """
    heldout = json.loads(Path(heldout_manifest_path or cfg.data.heldout_manifest).read_text())
    tokenizer = load_tokenizer(cfg)
    revisions = load_revisions()
    strata = [r for r in revisions["datasets"] if "QuixiMath" in r or "100BT" in r]
    n_strata = len(strata) + 1  # + reserved chat stratum
    quota = n_total // n_strata
    out: dict[str, Any] = {
        "seq_len": cfg.data.seq_len,
        "tokenizer": cfg.data.tokenizer,
        "tokenizer_revision": cfg.data.tokenizer_revision,
        "strata": {},
        "chat_stratum": {
            "status": "RESERVED — open user pin (amendment 2 §3.1: instruct dataset)",
            "quota": n_total - quota * len(strata),
        },
    }
    for repo in strata:
        files = heldout["sources"][repo]["files"][:1]  # probe from the first held-out shard
        sha = revisions["datasets"][repo]
        docs = (
            tokenize_raw_document(ex.get("text") or "", tokenizer, repo)
            for ex in stream_documents(repo, sha, files=files, columns=["text"])
        )
        seqs = []
        for seq in pack_stream(docs, cfg.data.seq_len):
            seqs.append(seq.sha256())
            if len(seqs) >= quota:
                break
        out["strata"][repo] = {"file": files[0], "n": len(seqs), "sha256": seqs}
    combined = hashlib.sha256(
        "".join(h for s in out["strata"].values() for h in s["sha256"]).encode()
    )
    out["combined_sha256"] = combined.hexdigest()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- audit


def data_audit(cfg: CambiaConfig, samples_per_repo: int = 32) -> list[dict]:
    """Plan §12.8: resolve all repos at pinned hashes, sample each, re-count in
    Gemma tokens. Returns one row per repo; the CLI prints the table."""
    tokenizer = load_tokenizer(cfg)
    revisions = load_revisions()
    rows = []
    for repo, sha in revisions["datasets"].items():
        row: dict[str, Any] = {"repo": repo, "revision": sha[:8]}
        try:
            n_bytes = 0
            n_tokens = 0
            n_docs = 0
            listing = hub_data_files(repo, sha)
            for ex in stream_documents(repo, sha, files=listing[:1], columns=["text"]):
                text = ex.get("text") or ""
                n_bytes += len(text.encode())
                n_tokens += len(tokenizer(text, add_special_tokens=False).input_ids)
                n_docs += 1
                if n_docs >= samples_per_repo:
                    break
            row.update(
                status="ok",
                sampled_docs=n_docs,
                sample_bytes=n_bytes,
                gemma_tokens=n_tokens,
                bytes_per_gemma_token=round(n_bytes / max(n_tokens, 1), 3),
            )
        except Exception as e:  # a repo failing to resolve is the audit's finding
            row.update(status=f"FAIL ({type(e).__name__}: {e})")
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cambia data tooling (stage 6).")
    parser.add_argument("command", choices=["audit", "heldout", "probe"])
    parser.add_argument("--config", type=Path, default=Path("configs/cambia_primary.yaml"))
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    cfg = CambiaConfig.from_yaml(args.config)
    if args.command == "audit":
        rows = data_audit(cfg, samples_per_repo=args.samples)
        for row in rows:
            print(json.dumps(row))
        bad = [r for r in rows if r.get("status") != "ok"]
        raise SystemExit(1 if bad else 0)
    if args.command == "heldout":
        manifest = build_heldout_manifest(args.out or cfg.data.heldout_manifest)
        for repo, entry in manifest["sources"].items():
            print(
                f"{repo}: {len(entry['files'])} files held out "
                f"(~{entry['est_tokens'] / 1e6:.0f}M est tokens of {entry['total_files']})"
            )
    if args.command == "probe":
        manifest = build_probe_manifest(cfg, args.out or cfg.data.probe_manifest)
        for repo, entry in manifest["strata"].items():
            print(f"{repo}: {entry['n']} sequences from {entry['file']}")
        print(f"combined: {manifest['combined_sha256'][:16]}…  chat stratum: RESERVED")


if __name__ == "__main__":
    main()


def token_share_interleave(
    stream_factories: dict[str, Callable[[], Iterator[TokenizedDoc]]],
    weights: dict[str, float],
    cycle: frozenset[str] = frozenset(),
) -> Iterator[tuple[str, TokenizedDoc]]:
    """Deterministic greedy token-deficit scheduler.

    Plan §3's fractions are TOKEN shares (1BT QuixiMath in 100BT = 1%), but doc-level
    sampling only matches token shares when mean doc lengths agree across sources —
    they don't (QuixiMath docs are far shorter than finepdfs). Each step feeds the
    source whose realized token share sits furthest below target: deterministic (no
    RNG at all — stronger than a seeded schedule), self-correcting under any
    doc-length disparity. Sources in `cycle` restart on exhaustion; any other
    exhaustion ends the stream.
    """
    names = sorted(n for n in weights if weights[n] > 0)
    counts = dict.fromkeys(names, 0)
    iters = {n: iter(stream_factories[n]()) for n in names}
    while True:
        total = sum(counts.values()) + 1
        name = max(names, key=lambda n: weights[n] - counts[n] / total)
        try:
            doc = next(iters[name])
        except StopIteration:
            if name in cycle:
                iters[name] = iter(stream_factories[name]())
                doc = next(iters[name])
            else:
                return
        counts[name] += len(doc.ids)
        yield name, doc


def _instruct_messages(example: dict) -> list[dict]:
    msgs = example.get("messages") or example.get("conversations")
    if msgs is None:
        raise ValueError(
            "instruct example has neither 'messages' nor 'conversations' — confirm the "
            "schema when the instruct dataset pins (amendment 2 §3.1)"
        )
    return msgs


def build_training_stream(cfg: CambiaConfig) -> Iterator[PackedSequence]:
    """The config-described mixture: primary blend + QuixiMath + instruct (once
    pinned), held-out shards excluded, packed to seq_len + 1 with CE masks."""
    tokenizer = load_tokenizer(cfg)
    heldout = json.loads(Path(cfg.data.heldout_manifest).read_text())

    def raw_source(repo: str, revision: str, tag: str):
        def factory():
            excl = heldout_files_for(heldout, repo)
            for ex in stream_documents(repo, revision, exclude=excl):
                yield tokenize_raw_document(
                    ex.get("text") or ex.get("markdown") or "", tokenizer, tag
                )

        return factory

    factories = {
        "primary": raw_source(cfg.data.primary_dataset, cfg.data.primary_revision, "primary"),
        "supplement": raw_source(
            cfg.data.supplement_dataset, cfg.data.supplement_revision, "supplement"
        ),
    }
    weights = {
        "primary": 1.0 - cfg.data.supplement_fraction - cfg.data.instruct_fraction,
        "supplement": cfg.data.supplement_fraction,
    }
    if cfg.data.instruct_fraction > 0:

        def instruct_factory():
            excl = heldout_files_for(heldout, cfg.data.instruct_dataset)
            for ex in stream_documents(
                cfg.data.instruct_dataset, cfg.data.instruct_revision, exclude=excl
            ):
                yield format_chat_document(_instruct_messages(ex), tokenizer)

        factories["instruct"] = instruct_factory
        weights["instruct"] = cfg.data.instruct_fraction

    docs = token_share_interleave(factories, weights, cycle=frozenset({"supplement", "instruct"}))
    yield from pack_stream((doc for _, doc in docs), cfg.data.seq_len)


def load_probe_sequences(
    cfg: CambiaConfig,
    per_stratum: int | None = None,
    cache_dir: str | Path = "outputs/probe_cache",
) -> dict:
    """Regenerate probe sequences from the pinned manifest, verify hashes, cache.

    Returns stratum -> [n, seq_len+1] int64 CPU tensors (the caller moves slices to
    device). Regeneration is deterministic (fixed files, fixed order); every
    sequence is checked against the committed hash manifest — drift is a hard error.
    """
    import torch

    manifest = json.loads(Path(cfg.data.probe_manifest).read_text())
    tag = manifest["combined_sha256"][:16]
    cache = Path(cache_dir) / f"probe_{tag}.safetensors"
    out: dict[str, torch.Tensor] = {}
    if cache.exists():
        from safetensors.torch import load_file

        loaded = load_file(str(cache))
        out = {k: v for k, v in loaded.items()}
    else:
        tokenizer = load_tokenizer(cfg)
        for repo, entry in manifest["strata"].items():
            sha = load_revisions()["datasets"][repo]
            docs = (
                tokenize_raw_document(ex.get("text") or "", tokenizer, repo)
                for ex in stream_documents(repo, sha, files=[entry["file"]], columns=["text"])
            )
            seqs = []
            for i, seq in enumerate(pack_stream(docs, manifest["seq_len"])):
                if seq.sha256() != entry["sha256"][i]:
                    raise ValueError(f"probe drift: {repo} sequence {i} hash mismatch vs manifest")
                seqs.append(seq.input_ids)
                if len(seqs) >= entry["n"]:
                    break
            out[repo] = torch.tensor(seqs, dtype=torch.int64)
        cache.parent.mkdir(parents=True, exist_ok=True)
        from safetensors.torch import save_file

        save_file(out, str(cache))
    if per_stratum is not None:
        out = {k: v[:per_stratum] for k, v in out.items()}
    return out
