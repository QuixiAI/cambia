"""Config-driven training loop (build-order stage 7; brief §9).

AdamW on trainable params only (A/bases and router in separate LR groups), bf16
autocast, grad clip, cosine-to-10% schedule with token-based warmup. Checkpoints save
delta only + optimizer state + data-stream position (resume determinism is tested).
Arms are configs, not code forks. Startup runs the freeze audit (brief §1.1).

First runs train on Apple silicon via the MPS device with the eager reference path
(DECISIONS.md #2); the same loop runs on CUDA/ROCm nodes later.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cambia.config import CambiaConfig


def resolve_device(spec: str) -> str:
    """Resolve a config device spec; 'auto' prefers mps > cuda > cpu."""
    if spec != "auto":
        return spec
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a Cambia arm from its YAML config.")
    parser.add_argument("config", type=Path, help="path to a configs/*.yaml arm config")
    args = parser.parse_args(argv)
    cfg = CambiaConfig.from_yaml(args.config)
    raise NotImplementedError(
        f"training loop lands in build-order stage 7; "
        f"config '{cfg.run.run_name}' parsed and validated OK"
    )


if __name__ == "__main__":
    main()
