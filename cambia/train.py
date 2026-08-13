"""Config-driven training loop (build-order stage 7; brief §9, amendment §2/§4).

Single-process, single-device — no distributed machinery (platform contract). AdamW on
trainable params only (A/bases and router in separate LR groups), bf16 autocast, grad
clip, cosine-to-10% schedule with token-based warmup. Checkpoints save delta only +
optimizer state + data-stream position (resume determinism is tested). Arms are
science configs; machinery comes from profile overlays (profiles/*.yaml). Startup runs
the freeze audit (brief §1.1) reporting the exact live trainable count.

First runs train on Apple silicon via MPS with the eager reference path; unsupported
MPS ops must fail loudly — the PYTORCH_ENABLE_MPS_FALLBACK detour is refused at
startup (amendment §2).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from cambia.config import CambiaConfig


def refuse_mps_fallback() -> None:
    """Amendment §2: no silent CPU detours; we decide per-op."""
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"):
        raise RuntimeError(
            "PYTORCH_ENABLE_MPS_FALLBACK is set; Cambia refuses silent CPU fallbacks "
            "(amendment §2). Unset it — unsupported ops must fail loudly."
        )


def resolve_device(spec: str) -> str:
    """Resolve a config device spec; 'auto' prefers mps > cuda. CPU is not a target."""
    if spec != "auto":
        return spec
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    raise RuntimeError(
        "no supported device: neither MPS nor CUDA is available, and CPU placement "
        "is banned by the platform contract (amendment §2)"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a Cambia arm from its YAML config.")
    parser.add_argument("config", type=Path, help="path to a configs/*.yaml arm config")
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="machinery overlay (profiles/*.yaml); arm science is overlay-immutable",
    )
    args = parser.parse_args(argv)
    refuse_mps_fallback()
    cfg = CambiaConfig.from_yaml(args.config, profile=args.profile)
    raise NotImplementedError(
        f"training loop lands in build-order stage 7; "
        f"config '{cfg.run.run_name}' parsed and validated OK "
        f"(kd.mode={cfg.kd.mode}, effective budget {cfg.run.effective_token_budget():,} tokens)"
    )


if __name__ == "__main__":
    main()
