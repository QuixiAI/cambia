"""Trunk loading, freeze audit, geometry cross-check, tensor-hash manifest (stage 2).

- `load_trunk`: the frozen Gemma-4 trunk from the pinned unsloth mirror (ungated; no
  auth dance). Every parameter `requires_grad=False` — frozen means frozen (brief §1.1).
- `freeze_audit`: the exact live parameter counts, per top-level component; at trunk
  stage the trainable count must be exactly 0. Stage 3 extends this to the
  adapter-bearing model, where the trainable count is compared against
  `config.estimated_trainable_params` (amendment 1 §1).
- `verify_geometry`: plan §2.1 numbers cross-checked against the actual checkpoint
  config. The checkpoint wins; mismatches are findings to report, not values to
  silently adopt (brief §1.8).
- `tensor_manifest`: per-tensor sha256 over the safetensors shards, recorded with
  shape/dtype into a committed manifest (amendment 2 §5 — mirror hygiene). Includes an
  optional spot byte-comparison against the gated `google/` originals when reachable.

CLI:  python -m cambia.trunk configs/cambia_primary.yaml
        [--manifest configs/manifests/trunk_tensors.json] [--origin-compare N]
        [--skip-model-load]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from cambia.config import CambiaConfig

# Plan §2.1 trunk geometry. Names follow HF config conventions; the checkpoint is the
# authority — verify_geometry reports deltas instead of asserting.
PLAN_GEOMETRY: dict[str, Any] = {
    "hidden_size": 1536,
    "num_hidden_layers": 35,
    "intermediate_size": 6144,
    "vocab_size": 262_144,
    "head_dim": 256,
    "num_attention_heads": 8,
    "num_key_value_heads": 1,
}


def apply_memory_budget(fraction: float) -> None:
    """Cap the MPS allocator at a fraction of the recommended working set.

    DECISIONS #38: an over-budget allocation must raise, never drive the machine
    into unified-memory swap death. Call at every real-model entrypoint.
    """
    import torch

    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(fraction)


class TrunkError(RuntimeError):
    """Freeze-audit or loader contract violation."""


def _text_config(hf_config: Any) -> Any:
    """The LM sub-config: multimodal Gemma checkpoints nest it under text_config."""
    return getattr(hf_config, "text_config", hf_config)


def _field_value(text: Any, field: str) -> Any:
    """Read a config field, resolving heterogeneous per-layer attrs to a list.

    transformers 5 raises AmbiguousGlobalPerLayerAttributeError for attributes that
    may vary across layers (found on the real gemma-4 checkpoint); we want the actual
    per-layer values — the checkpoint is the authority, homogeneity is the claim
    under test.
    """
    try:
        return getattr(text, field, None)
    except Exception as e:
        if type(e).__name__ != "AmbiguousGlobalPerLayerAttributeError":
            raise
        return [getattr(lc, field, None) for lc in text.per_layer_config]


def effective_intermediate_sizes(text_config: Any) -> list[int]:
    """Actual per-layer MLP widths, resolving use_double_wide_mlp.

    The config attribute alone is a trap (DECISIONS #30): Gemma4TextMLP doubles
    intermediate_size on the num_kv_shared_layers tail layers when
    use_double_wide_mlp is set. This mirrors that computation.
    """
    base = _field_value(text_config, "intermediate_size")
    n_layers = text_config.num_hidden_layers
    if isinstance(base, (list, tuple)):
        widths = list(base)
    else:
        widths = [base] * n_layers
    if getattr(text_config, "use_double_wide_mlp", False):
        n_shared = getattr(text_config, "num_kv_shared_layers", 0)
        first_wide = n_layers - n_shared
        if n_shared > 0:
            widths = [w * 2 if i >= first_wide else w for i, w in enumerate(widths)]
    return widths


def verify_geometry(hf_config: Any) -> list[dict[str, Any]]:
    """Compare plan §2.1 against the checkpoint config; return the mismatch list."""
    text = _text_config(hf_config)
    mismatches = []
    for field, planned in PLAN_GEOMETRY.items():
        if field == "intermediate_size":
            actual = effective_intermediate_sizes(text)
        else:
            actual = _field_value(text, field)
        # Per-layer lists (e.g. intermediate_size in matryoshka-style checkpoints):
        # equal if every layer matches the planned scalar.
        if isinstance(actual, (list, tuple)):
            ok = all(a == planned for a in actual)
            actual_repr: Any = actual if len(set(actual)) > 1 else f"[{actual[0]}] x {len(actual)}"
        else:
            ok = actual == planned
            actual_repr = actual
        if not ok:
            mismatches.append({"field": field, "plan": planned, "checkpoint": actual_repr})
    return mismatches


def freeze_all(model: Any) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def freeze_audit(model: Any, expect_trainable: int = 0) -> dict[str, Any]:
    """Exact live parameter counts; raises TrunkError on any unexpected trainable."""
    by_component: dict[str, int] = {}
    total = 0
    trainable = 0
    trainable_names: list[str] = []
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        parts = name.split(".")
        component = ".".join(parts[:2]) if len(parts) > 1 else parts[0]
        by_component[component] = by_component.get(component, 0) + n
        if p.requires_grad:
            trainable += n
            trainable_names.append(name)
    if trainable != expect_trainable:
        raise TrunkError(
            f"freeze audit: {trainable:,} trainable params (expected {expect_trainable:,}); "
            f"offenders: {trainable_names[:10]}"
        )
    return {
        "total_params": total,
        "trainable_params": trainable,
        "by_component": dict(sorted(by_component.items(), key=lambda kv: -kv[1])),
    }


def load_trunk(cfg: CambiaConfig, device: str | None = None) -> Any:
    """Load the pinned trunk checkpoint, frozen, in cfg.run.trunk_dtype."""
    import torch
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if cfg.run.trunk_dtype == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.base_model,
        revision=cfg.model.base_revision,
        dtype=dtype,
    )
    freeze_all(model)
    model.eval()
    if device is not None:
        model.to(device)
    return model


def _tensor_bytes(t: Any) -> bytes:
    import torch

    flat = t.detach().contiguous().flatten()
    return flat.view(torch.uint8).numpy().tobytes()


def tensor_manifest(snapshot_dir: str | Path) -> dict[str, Any]:
    """Per-tensor sha256/shape/dtype over every safetensors shard in a snapshot."""
    from safetensors import safe_open

    snapshot_dir = Path(snapshot_dir)
    shards = sorted(snapshot_dir.glob("*.safetensors"))
    if not shards:
        raise TrunkError(f"no safetensors shards under {snapshot_dir}")
    tensors: dict[str, dict[str, Any]] = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                tensors[key] = {
                    "shard": shard.name,
                    "shape": list(t.shape),
                    "dtype": str(t.dtype).removeprefix("torch."),
                    "sha256": hashlib.sha256(_tensor_bytes(t)).hexdigest(),
                }
    return {"n_tensors": len(tensors), "tensors": dict(sorted(tensors.items()))}


def origin_spot_compare(
    mirror_dir: str | Path, origin_repo: str, sample_keys: list[str]
) -> dict[str, Any]:
    """Byte-compare a handful of tensors against the (gated) google original.

    Mirrors can drift; this closes the question for the cost of a coffee — or records
    'unreachable' honestly (amendment 2 §5).
    """
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    mirror_dir = Path(mirror_dir)
    try:
        try:
            index_path = hf_hub_download(origin_repo, "model.safetensors.index.json")
            weight_map = json.loads(Path(index_path).read_text())["weight_map"]
        except Exception:
            # Single-file layout (the google/gemma-4 originals): every key in one shard.
            single = hf_hub_download(origin_repo, "model.safetensors")
            weight_map = None
    except Exception as e:  # gated, no auth, offline, ...
        return {"origin": origin_repo, "status": f"unreachable ({type(e).__name__})"}

    results = {}
    fetched: dict[str, str] = {}
    for key in sample_keys:
        if weight_map is None:
            origin_path = single
        else:
            shard_name = weight_map.get(key)
            if shard_name is None:
                results[key] = "absent-in-origin"
                continue
            if shard_name not in fetched:
                fetched[shard_name] = hf_hub_download(origin_repo, shard_name)
            origin_path = fetched[shard_name]
        with safe_open(origin_path, framework="pt") as f:
            if key not in f.keys():
                results[key] = "absent-in-origin"
                continue
            origin_hash = hashlib.sha256(_tensor_bytes(f.get_tensor(key))).hexdigest()
        mirror_shards = sorted(mirror_dir.glob("*.safetensors"))
        mirror_hash = None
        for shard in mirror_shards:
            with safe_open(str(shard), framework="pt") as f:
                if key in f.keys():
                    mirror_hash = hashlib.sha256(_tensor_bytes(f.get_tensor(key))).hexdigest()
                    break
        results[key] = "match" if origin_hash == mirror_hash else "MISMATCH"
    return {"origin": origin_repo, "status": "compared", "tensors": results}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stage-2 trunk audit.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--manifest", type=Path, default=None, help="write tensor manifest here")
    parser.add_argument("--origin-compare", type=int, default=0, metavar="N")
    parser.add_argument("--skip-model-load", action="store_true")
    args = parser.parse_args(argv)
    cfg = CambiaConfig.from_yaml(args.config)

    from huggingface_hub import snapshot_download
    from transformers import AutoConfig

    print(f"== stage-2 trunk audit: {cfg.model.base_model} @ {cfg.model.base_revision[:8]} ==")
    snapshot = snapshot_download(cfg.model.base_model, revision=cfg.model.base_revision)
    hf_config = AutoConfig.from_pretrained(cfg.model.base_model, revision=cfg.model.base_revision)

    mismatches = verify_geometry(hf_config)
    if mismatches:
        print("geometry MISMATCHES (checkpoint wins; report these):")
        for m in mismatches:
            print(f"  {m['field']}: plan={m['plan']} checkpoint={m['checkpoint']}")
    else:
        print("geometry: all plan §2.1 fields match the checkpoint")

    manifest = None
    if args.manifest:
        if args.manifest.exists():
            manifest = json.loads(args.manifest.read_text())
            if manifest.get("revision") != cfg.model.base_revision:
                manifest = None  # stale: different pinned revision
        if manifest is None:
            manifest = tensor_manifest(snapshot)
            manifest["repo"] = cfg.model.base_model
            manifest["revision"] = cfg.model.base_revision
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            args.manifest.write_text(json.dumps(manifest, indent=1))
        print(f"tensor manifest: {manifest['n_tensors']} tensors ({args.manifest})")

    if args.origin_compare:
        manifest = manifest or tensor_manifest(snapshot)
        keys = list(manifest["tensors"])[:: max(1, len(manifest["tensors"]) // args.origin_compare)]
        keys = keys[: args.origin_compare]
        # The origin of the -it mirror is google's -it repo — same variant, not base.
        origin = cfg.model.base_model.replace("unsloth/", "google/")
        result = origin_spot_compare(snapshot, origin, keys)
        print(f"origin spot-compare vs {origin}: {result['status']}")
        for k, v in result.get("tensors", {}).items():
            print(f"  {k}: {v}")

    if not args.skip_model_load:
        model = load_trunk(cfg)
        audit = freeze_audit(model, expect_trainable=0)
        print(
            f"freeze audit: trainable={audit['trainable_params']:,} (exact), "
            f"total={audit['total_params']:,}"
        )
        for comp, n in audit["by_component"].items():
            print(f"  {comp}: {n:,}")


if __name__ == "__main__":
    main()
