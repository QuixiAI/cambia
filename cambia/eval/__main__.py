"""Eval CLI (stage 8):  python -m cambia.eval <cmd> [--config ...] [--profile ...]

heldout   per-source held-out per-seq CE (+ dominant-expert tags) for one model
precheck  denominator pre-check memo numbers (E2B-it vs E4B-it) — gates KD runs
serving   decode tokens/s, wrapped vs bare trunk, B in {1,4,16,64}
identity  zero-A eval identity: wrapped-at-init vs bare trunk held-out losses
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cambia.config import CambiaConfig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cambia eval tooling (stage 8).")
    parser.add_argument("command", choices=["heldout", "precheck", "serving", "identity"])
    parser.add_argument("--config", type=Path, default=Path("configs/cambia_primary.yaml"))
    parser.add_argument("--profile", type=Path, default=Path("profiles/metal_pilot.yaml"))
    parser.add_argument("--delta", type=Path, default=None, help="trained delta safetensors")
    parser.add_argument("--seqs", type=int, default=24, help="sequences per source")
    args = parser.parse_args(argv)
    cfg = CambiaConfig.from_yaml(args.config, profile=args.profile)

    if args.command == "precheck":
        from cambia.eval.precheck import run_precheck

        print(json.dumps(run_precheck(cfg, seqs_per_source=args.seqs), indent=1))
        return

    from cambia.eval.heldout import build_eval_model, per_source_heldout

    if args.command == "heldout":
        model, wrapped = build_eval_model(cfg, delta_path=args.delta)
        out = per_source_heldout(model, cfg, args.seqs, wrapped=wrapped)
        print(json.dumps(out, indent=1))
        return

    if args.command == "identity":
        from cambia.modeling_cambia import apply_kernel_backend, cambiafy
        from cambia.router import router_factory_from_config
        from cambia.trunk import apply_memory_budget, load_trunk

        # ONE instance, scored before and after wrapping in place: cross-instance
        # MPS ULP variance would confound a two-instance comparison (DECISIONS #37).
        apply_memory_budget(cfg.run.mps_memory_fraction)
        model = load_trunk(cfg, device="mps")
        bare_out = per_source_heldout(model, cfg, args.seqs)
        wrapped = cambiafy(model, cfg, router_factory=router_factory_from_config(cfg))
        apply_kernel_backend(wrapped, cfg.run.kernel_backend)
        wrap_out = per_source_heldout(model, cfg, args.seqs)
        report = {}
        for repo in bare_out:
            a = bare_out[repo]["seq_losses"]
            b = wrap_out[repo]["seq_losses"]
            report[repo] = {
                "identical": a == b,
                "max_abs_diff": max(abs(x - y) for x, y in zip(a, b, strict=True)),
            }
        print(json.dumps(report, indent=1))
        bad = [r for r, v in report.items() if not v["identical"]]
        raise SystemExit(1 if bad else 0)

    if args.command == "serving":
        import torch

        from cambia.eval.serving import serving_bench
        from cambia.trunk import apply_memory_budget, load_trunk

        apply_memory_budget(cfg.run.mps_memory_fraction)
        vocab = 262_144
        bare = load_trunk(cfg, device="mps")
        bare_rates = serving_bench(bare, vocab)
        del bare
        torch.mps.empty_cache()
        model, wrapped = build_eval_model(cfg, delta_path=args.delta)
        wrapped_rates = serving_bench(model, vocab)
        print(
            json.dumps(
                {
                    "trunk_tok_s": bare_rates,
                    "cambia_tok_s": wrapped_rates,
                    "ratio": {b: round(wrapped_rates[b] / bare_rates[b], 3) for b in bare_rates},
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
