"""Config-driven training loop (build-order stage 7; brief §9, amendments).

Single-process, single-device. AdamW on trainable params only (adapters and router
in separate LR groups), token-based warmup + cosine-to-fraction schedule, grad clip,
gradient accumulation to the global batch. Precision scheme: trunk runs natively in
run.trunk_dtype (bf16 default); adapters/router are stored fp32 and cast per-forward
(the anchor-tested path) — no autocast machinery. Losses follow the logits
discipline (chunked, checkpointed). KD: online resident teacher (Metal pilot) or
cache mode (raises until a cache exists — C1). Staged router arm: k-means key init
from the first batch's per-layer hidden states, frozen until staged_freeze_tokens.

Checkpoints: delta safetensors + optimizer state + train state (step, tokens,
microbatches consumed) + RNG states. Resume replays the deterministic stream to the
recorded position and continues bit-for-bit (tested).

Startup contract: refuse PYTORCH_ENABLE_MPS_FALLBACK; freeze audit must equal the
config estimator exactly. Telemetry (brief §8) snapshots on cadence over the pinned
probe set. JSONL logging always (brief §2).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Iterator
from pathlib import Path

import torch

from cambia.config import CambiaConfig, estimated_trainable_params

__all__ = ["Trainer", "main", "refuse_mps_fallback", "resolve_device"]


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
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    raise RuntimeError(
        "no supported device: neither MPS nor CUDA is available, and CPU placement "
        "is banned by the platform contract (amendment §2)"
    )


def _mem_gb() -> float:
    if torch.backends.mps.is_available():
        return torch.mps.current_allocated_memory() / 1e9
    return 0.0


class Trainer:
    def __init__(
        self,
        cfg: CambiaConfig,
        model: torch.nn.Module | None = None,
        teacher: torch.nn.Module | None = None,
        stream_factory=None,
        out_dir: str | Path | None = None,
    ):
        refuse_mps_fallback()
        self.cfg = cfg
        self.device = torch.device(resolve_device(cfg.run.device))
        from cambia.trunk import apply_memory_budget

        apply_memory_budget(cfg.run.mps_memory_fraction)
        self.out = Path(out_dir or cfg.run.output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out / "log.jsonl"
        self.mem_marks: dict[str, float] = {}

        from cambia.modeling_cambia import apply_kernel_backend, cambiafy
        from cambia.router import router_factory_from_config
        from cambia.trunk import _text_config, freeze_audit, load_trunk

        if model is None:
            model = load_trunk(cfg, device=str(self.device))
        self.model = model
        self.mem_marks["trunk"] = _mem_gb()
        self.wrapped = cambiafy(model, cfg, router_factory=router_factory_from_config(cfg))
        apply_kernel_backend(self.wrapped, cfg.run.kernel_backend)
        self.mem_marks["adapters"] = _mem_gb()
        expected = estimated_trainable_params(cfg)["total"]
        self.audit = freeze_audit(model, expect_trainable=expected)
        if cfg.run.activation_checkpointing:
            # Per-layer recompute (brief §3): backward holds ~one layer's
            # activations instead of 35 layers of retained fp32 lanes.
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            # HF's GradientCheckpointingLayer only checkpoints when training=True —
            # in eval() it silently retains everything (the OOM-incident root cause,
            # DECISIONS #38). The trunk has no dropout and router BN is config-gated
            # off, so train mode is numerically identical for this stack.
            self.model.train()
        self.softcap = getattr(_text_config(model.config), "final_logit_softcapping", None)
        self._needs_router_losses = cfg.losses.alpha_lb > 0 or cfg.losses.alpha_z > 0
        if self._needs_router_losses:
            for w in self.wrapped:
                if hasattr(w.router, "capture_aux"):
                    w.router.capture_aux = True
                else:
                    self._needs_router_losses = False  # hash/none: no router losses

        self.teacher = teacher
        if cfg.losses.lambda_kd > 0 and self.teacher is None:
            if cfg.kd.mode == "cache":
                raise NotImplementedError(
                    "kd.mode=cache needs a built cache (C1); the Metal pilot runs "
                    "kd.mode=online (profiles/metal_pilot.yaml)"
                )
            from transformers import AutoModelForCausalLM

            dtype = torch.bfloat16 if cfg.run.trunk_dtype == "bf16" else torch.float32
            self.teacher = AutoModelForCausalLM.from_pretrained(
                cfg.losses.teacher_model, revision=cfg.losses.teacher_revision, dtype=dtype
            )
            self.teacher.requires_grad_(False)
            self.teacher.eval()
            self.teacher.to(self.device)
        self.mem_marks["teacher"] = _mem_gb()

        adapters, routers = [], []
        for name, p in model.named_parameters():
            if p.requires_grad:
                (routers if ".router." in name else adapters).append(p)
        groups = [{"params": adapters, "lr": cfg.optim.lr_adapter, "base_lr": cfg.optim.lr_adapter}]
        if routers:
            groups.append(
                {"params": routers, "lr": cfg.optim.lr_router, "base_lr": cfg.optim.lr_router}
            )
        self.opt = torch.optim.AdamW(groups, weight_decay=cfg.optim.weight_decay, fused=True)
        self.trainable = adapters + routers

        seq = cfg.data.seq_len
        self.accum = max(1, cfg.run.global_batch_tokens // (cfg.run.micro_batch_seqs * seq))
        self.stream_factory = stream_factory or (lambda: self._real_stream())
        self.state = {"step": 0, "tokens": 0, "micros": 0}
        self._staged_pending = cfg.router.variant == "staged"
        self._staged_frozen = False
        self.telemetry = None  # built lazily at first snapshot

        self.wandb = None
        if cfg.run.wandb_enabled:
            import re

            import wandb

            self.wandb = wandb.init(
                project=cfg.run.wandb_project,
                name=cfg.run.run_name,
                # deterministic id: resumed runs continue the same wandb run
                id=re.sub(r"[^a-zA-Z0-9_-]", "-", cfg.run.run_name),
                resume="allow",
                config=cfg.to_dict(),
                dir=str(self.out),
            )

    # ------------------------------------------------------------ data

    def _real_stream(self):
        from cambia.data import build_training_stream

        return build_training_stream(self.cfg)

    def _batches(self) -> Iterator[dict]:
        """PackedSequence stream -> device microbatches [B, L+1]."""
        b = self.cfg.run.micro_batch_seqs
        ids_buf, mask_buf = [], []
        for seq in self.stream_factory():
            ids_buf.append(seq.input_ids)
            mask_buf.append(seq.ce_mask)
            if len(ids_buf) == b:
                yield {
                    "input_ids": torch.tensor(ids_buf, dtype=torch.int64, device=self.device),
                    "ce_mask": torch.tensor(mask_buf, dtype=torch.bool, device=self.device),
                }
                ids_buf, mask_buf = [], []

    # ------------------------------------------------------------ schedule

    def _lr_scale(self) -> float:
        tokens = self.state["tokens"]
        warm = self.cfg.optim.warmup_tokens
        total = self.cfg.run.effective_token_budget()
        if warm > 0 and tokens < warm:
            return tokens / warm
        if self.cfg.optim.schedule == "constant":
            return 1.0
        frac = min((tokens - warm) / max(total - warm, 1), 1.0)
        floor = self.cfg.optim.final_lr_fraction
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * frac))

    # ------------------------------------------------------------ staged arm

    @torch.no_grad()
    def _staged_init(self, batch: dict) -> None:
        """k-means key init from this batch's per-layer mlp inputs, then freeze."""
        from cambia.router import kmeans_init_keys_

        captured: dict[int, torch.Tensor] = {}
        hooks = []
        for i, w in enumerate(self.wrapped):

            def mk(i):
                def hook(mod, args):
                    captured[i] = args[0].detach().reshape(-1, args[0].shape[-1])

                return hook

            hooks.append(w.register_forward_pre_hook(mk(i)))
        self.model.model(batch["input_ids"][:, :-1], use_cache=False)
        for h in hooks:
            h.remove()
        for i, w in enumerate(self.wrapped):
            kmeans_init_keys_(w.router, captured[i].float(), seed=self.cfg.run.seed + i)
            w.router.freeze_()
        self._staged_frozen = True
        self._staged_pending = False

    def _staged_maybe_unfreeze(self) -> None:
        if self._staged_frozen and self.state["tokens"] >= self.cfg.router.staged_freeze_tokens:
            for w in self.wrapped:
                w.router.unfreeze_()
            self._staged_frozen = False

    # ------------------------------------------------------------ training

    def _microbatch_loss(self, batch: dict) -> dict[str, float]:
        from cambia.cache_teacher import teacher_topk_for_sequences
        from cambia.losses import balance_and_z_losses, chunked_lm_losses

        cfg = self.cfg
        ids = batch["input_ids"]
        inputs = ids[:, :-1]
        targets = ids[:, 1:].reshape(-1)
        # ce_mask is per input token; the mask for target position t is the mask of
        # the PREDICTED token (position t+1 in the packed row).
        mask = batch["ce_mask"][:, 1:].reshape(-1)
        if cfg.losses.ce_mask == "none":
            mask = torch.ones_like(mask)

        t_vals = t_idx = None
        if self.teacher is not None and cfg.losses.lambda_kd > 0:
            t_vals, t_idx = teacher_topk_for_sequences(
                self.teacher, ids, cfg.losses.kd_top_k, batch_seqs=ids.shape[0]
            )
            t_vals = t_vals.reshape(-1, cfg.losses.kd_top_k).float()
            t_idx = t_idx.reshape(-1, cfg.losses.kd_top_k)

        hidden = self.model.model(inputs, use_cache=False).last_hidden_state
        hidden = hidden.reshape(-1, hidden.shape[-1])
        lm = chunked_lm_losses(
            hidden,
            self.model.lm_head.weight,
            targets,
            mask,
            teacher_vals=t_vals,
            teacher_idx=t_idx,
            softcap=self.softcap,
            temperature=cfg.losses.kd_temperature,
            tail_mode=cfg.kd.tail_mode,
        )
        lam = cfg.losses.lambda_kd if t_vals is not None else 0.0
        total = lam * lm["kd"] + (1 - lam) * lm["ce"]

        lb_val = z_val = 0.0
        if self._needs_router_losses:
            lb = z = None
            for w in self.wrapped:
                out = balance_and_z_losses(
                    w.router.last_aux,
                    num_experts=cfg.model.num_experts,
                    n1=cfg.router.sub_keys[0],
                    n2=cfg.router.sub_keys[1],
                    top_k=cfg.model.top_k,
                    candidate_top_k=cfg.router.candidate_top_k,
                )
                lb = out["lb"] if lb is None else lb + out["lb"]
                z = out["z"] if z is None else z + out["z"]
            lb = lb / len(self.wrapped)
            z = z / len(self.wrapped)
            total = total + cfg.losses.alpha_lb * lb + cfg.losses.alpha_z * z
            lb_val, z_val = lb.item(), z.item()

        (total / self.accum).backward()
        return {
            "loss": total.item(),
            "ce": lm["ce"].item(),
            "kd": lm["kd"].item() if t_vals is not None else None,
            "lb": lb_val,
            "z": z_val,
        }

    def train(self, max_steps: int | None = None) -> list[dict]:
        cfg = self.cfg
        budget = cfg.run.effective_token_budget()
        seq_tokens = cfg.run.micro_batch_seqs * cfg.data.seq_len
        history: list[dict] = []
        batches = self._batches()
        # Resume: replay the deterministic stream to the recorded position.
        for _ in range(self.state["micros"]):
            next(batches)

        while self.state["tokens"] < budget:
            if max_steps is not None and len(history) >= max_steps:
                break
            step_t0 = time.time()
            self.opt.zero_grad(set_to_none=True)
            parts_acc: dict[str, float] = {}
            for _ in range(self.accum):
                try:
                    batch = next(batches)
                except StopIteration:
                    return history  # stream exhausted
                if self._staged_pending:
                    self._staged_init(batch)
                parts = self._microbatch_loss(batch)
                self.state["micros"] += 1
                self.state["tokens"] += seq_tokens
                for k, v in parts.items():
                    if v is not None:
                        parts_acc[k] = parts_acc.get(k, 0.0) + v / self.accum
            torch.nn.utils.clip_grad_norm_(self.trainable, cfg.optim.grad_clip)
            scale = self._lr_scale()
            for g in self.opt.param_groups:
                g["lr"] = g["base_lr"] * scale
            self.opt.step()
            self.state["step"] += 1
            self._staged_maybe_unfreeze()

            dt = time.time() - step_t0
            line = {
                "step": self.state["step"],
                "tokens": self.state["tokens"],
                **{k: round(v, 4) for k, v in parts_acc.items()},
                "lr_scale": round(scale, 5),
                "tok_per_s": round(self.accum * seq_tokens / dt, 1),
                "mem_gb": round(_mem_gb(), 2),
            }
            history.append(line)
            with self.log_path.open("a") as f:
                f.write(json.dumps(line) + "\n")
            if self.wandb is not None:
                self.wandb.log(
                    {k: v for k, v in line.items() if isinstance(v, int | float)},
                    step=self.state["step"],
                )

            if self.state["step"] % cfg.run.telemetry_every_steps == 0:
                self._telemetry_snapshot()
            if self.state["step"] % cfg.run.checkpoint_every_steps == 0:
                self.save_checkpoint("latest")
        return history

    # ------------------------------------------------------------ telemetry

    def _telemetry_snapshot(self) -> None:
        try:
            probe = self._load_probe()
        except Exception as e:  # probe unavailable (tests, missing manifest)
            with self.log_path.open("a") as f:
                f.write(json.dumps({"telemetry_skipped": f"{type(e).__name__}: {e}"}) + "\n")
            return
        from cambia.telemetry import TelemetryRecorder

        if self.telemetry is None:
            self.telemetry = TelemetryRecorder(
                n_layers=len(self.wrapped),
                num_experts=self.cfg.model.num_experts,
                jsonl_path=self.out / "telemetry.jsonl",
            )
        line = self.telemetry.snapshot(
            self.model,
            self.wrapped,
            probe,
            step=self.state["step"],
            tokens=self.state["tokens"],
            artifact_dir=self.out / "telemetry",
        )
        if self.wandb is not None:
            self.wandb.log(
                {
                    f"telemetry/{k}": v
                    for k, v in line.items()
                    if isinstance(v, int | float) and k not in ("step", "tokens")
                },
                step=self.state["step"],
            )

    def _load_probe(self) -> dict[str, list[torch.Tensor]]:
        if getattr(self, "_probe_cache", None) is None:
            from cambia.data import load_probe_sequences

            per = self.cfg.run.telemetry_probe_seqs
            strata = load_probe_sequences(self.cfg, per_stratum=per)
            b = max(1, self.cfg.run.micro_batch_seqs)
            self._probe_cache = {
                name: [seqs[i : i + b, :-1].to(self.device) for i in range(0, seqs.shape[0], b)]
                for name, seqs in strata.items()
            }
        return self._probe_cache

    # ------------------------------------------------------------ checkpoints

    def save_checkpoint(self, tag: str) -> Path:
        from cambia.modeling_cambia import save_delta

        ckpt = self.out / f"ckpt_{tag}"
        ckpt.mkdir(parents=True, exist_ok=True)
        save_delta(self.model, ckpt / "delta.safetensors")
        torch.save(self.opt.state_dict(), ckpt / "optim.pt")
        rng = {"torch": torch.get_rng_state()}
        if self.device.type == "mps":
            rng["mps"] = torch.mps.get_rng_state()
        torch.save(rng, ckpt / "rng.pt")
        (ckpt / "state.json").write_text(
            json.dumps(
                {
                    **self.state,
                    "run_name": self.cfg.run.run_name,
                    "trainable": self.audit["trainable_params"],
                    "staged_frozen": self._staged_frozen,
                }
            )
        )
        return ckpt

    def load_checkpoint(self, ckpt: str | Path) -> None:
        from cambia.modeling_cambia import load_delta

        ckpt = Path(ckpt)
        load_delta(self.model, ckpt / "delta.safetensors")
        # map_location="cpu": Optimizer.load_state_dict moves moment tensors to the
        # param device itself but keeps AdamW step counters on CPU (their normal
        # home). Forcing everything to mps puts bias correction on a different
        # compute path than an uninterrupted run and breaks bitwise resume (ULP
        # drift, caught by test_resume_determinism).
        self.opt.load_state_dict(torch.load(ckpt / "optim.pt", map_location="cpu"))
        state = json.loads((ckpt / "state.json").read_text())
        self.state = {k: state[k] for k in ("step", "tokens", "micros")}
        self._staged_frozen = state.get("staged_frozen", False)
        if self._staged_frozen:
            for w in self.wrapped:
                w.router.freeze_()
        self._staged_pending = False  # keys came back with the delta
        rng = torch.load(ckpt / "rng.pt", map_location="cpu")
        torch.set_rng_state(rng["torch"])
        if self.device.type == "mps" and "mps" in rng:
            torch.mps.set_rng_state(rng["mps"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a Cambia arm from its YAML config.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--profile", type=Path, default=None, help="machinery overlay")
    parser.add_argument("--resume", type=Path, default=None, help="checkpoint dir to resume")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--profile-steps",
        type=int,
        default=None,
        help="run N steps, print the memory/throughput table, exit (smoke report input)",
    )
    args = parser.parse_args(argv)
    cfg = CambiaConfig.from_yaml(args.config, profile=args.profile)
    trainer = Trainer(cfg)
    print(
        f"run '{cfg.run.run_name}': trainable={trainer.audit['trainable_params']:,} "
        f"(estimator exact), accum={trainer.accum}, kd.mode={cfg.kd.mode}, "
        f"effective budget={cfg.run.effective_token_budget():,} tokens"
    )
    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"resumed at step {trainer.state['step']} ({trainer.state['tokens']:,} tokens)")
    steps = args.profile_steps if args.profile_steps is not None else args.max_steps
    history = trainer.train(max_steps=steps)
    if args.profile_steps is not None and history:
        marks = trainer.mem_marks
        table = {
            "mem_trunk_gb": round(marks.get("trunk", 0), 2),
            "mem_adapters_gb": round(marks.get("adapters", 0) - marks.get("trunk", 0), 2),
            "mem_teacher_gb": round(marks.get("teacher", 0) - marks.get("adapters", 0), 2),
            "mem_peak_step_gb": max(h["mem_gb"] for h in history),
            "tok_per_s_median": sorted(h["tok_per_s"] for h in history)[len(history) // 2],
            "steps": len(history),
            "loss_first": history[0]["loss"],
            "loss_last": history[-1]["loss"],
        }
        print(json.dumps(table, indent=1))
    trainer.save_checkpoint("final")
    if trainer.wandb is not None:
        trainer.wandb.finish()


if __name__ == "__main__":
    main()
