"""Run-configuration schema for Cambia (build-order stage 1).

One YAML file per arm/run (plan §5): geometry, router variant, init, losses, optimizer,
data stream, telemetry cadence. `CambiaConfig.from_yaml` is the single entry point.
Unknown keys and missing required keys are hard errors so a typo cannot silently
change an arm; `validate()` enforces the cross-field invariants (product-key geometry,
dense-LoRA-control shape, warmup < budget, packed-batch divisibility).
"""

from __future__ import annotations

import dataclasses
import types
from dataclasses import MISSING, dataclass, field
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml

__all__ = [
    "OVERLAY_ALLOWED_KEYS",
    "CambiaConfig",
    "ConfigError",
    "DataConfig",
    "KDConfig",
    "LossConfig",
    "ModelConfig",
    "OptimConfig",
    "RouterConfig",
    "RunConfig",
    "apply_profile",
    "estimated_trainable_params",
]


class ConfigError(ValueError):
    """Unknown key, missing required key, wrong type, or invalid value in a run config."""


@dataclass
class RunConfig:
    run_name: str
    output_dir: str = "outputs"
    seed: int = 0
    # "auto" resolves mps > cuda. CPU placement is banned by the platform contract
    # (amendment §2); first runs train on Apple silicon (DECISIONS.md #2, #15).
    device: str = "auto"
    # "reference" is the eager oracle path (plan §7); "compile" is torch.compile
    # over the collapsed forward (parity-gated, DECISIONS #39); "metal" flips on
    # vendored ops with green parity tests (amendment §5); "hip" is reserved.
    kernel_backend: str = "reference"
    precision: str = "bf16"
    trunk_dtype: str = "bf16"  # fp32 fallback kept loaded and ready (amendment §2)
    token_budget: int = 100_000_000_000
    # Profile-overlay cap (e.g. the Metal pilot); the arm keeps its science budget.
    token_budget_cap: int | None = None
    global_batch_tokens: int = 3_997_696  # ≈4M (plan §4.3), kept a multiple of seq_len
    micro_batch_seqs: int = 4
    telemetry_every_steps: int = 500
    telemetry_probe_seqs: int = 64  # probe sequences per stratum per snapshot
    checkpoint_every_steps: int = 1000
    # Platform-safety guards (DECISIONS #38, added after the bench OOM took the
    # machine down): a hard MPS allocator budget — exceeding it is a loud OOM, not
    # swap death — and per-layer activation recompute (brief §3 mandates it; the
    # k-loop's lane tensors otherwise sit in the autograd graph, ~GBs per layer).
    mps_memory_fraction: float = 0.7
    activation_checkpointing: bool = True
    wandb_enabled: bool = False
    wandb_project: str = "cambia"

    def effective_token_budget(self) -> int:
        if self.token_budget_cap is None:
            return self.token_budget
        return min(self.token_budget, self.token_budget_cap)


@dataclass
class ModelConfig:
    # Ungated mirror, -it variant (user pin; plan §2.1 said pretrained — DECISIONS.md #20).
    base_model: str = "unsloth/gemma-4-E2B-it"
    base_revision: str = "main"  # pin by commit hash at C0 (plan §12.8)
    # Trunk geometry per plan §2.1; verified against the real checkpoint at stage 2.
    d_model: int = 1536
    n_layers: int = 35
    d_ff: int = 6144  # base width; wide layers run 2x (see n_wide_layers)
    # Checkpoint reality (DECISIONS #30): use_double_wide_mlp doubles d_ff on the
    # num_kv_shared_layers tail layers — 20 of 35 for gemma-4-E2B (layers 15-34).
    n_wide_layers: int = 20
    num_experts: int = 2048  # E
    top_k: int = 8  # N, experts per token per layer
    rank: int = 16  # r
    adapter_init: str = "pissa"  # "pissa" | "covariance" (covariance is a stubbed option)
    # G_b basis-family ladder (amendment §1.2): expert e = i*64+j belongs to family
    # i // (sub_keys[0] / G_b); router untouched. 1 = shared bases (the primary).
    basis_families: int = 1


@dataclass
class RouterConfig:
    variant: str = "product_key"  # "product_key" | "hash" | "staged" | "none" (dense LoRA)
    query_dim: int = 256  # split into two halves for the two sub-key spaces
    sub_keys: list[int] = field(default_factory=lambda: [32, 64])  # E = n1 * n2
    candidate_top_k: int = 8  # top-k per sub-key space; final top-k over the k*k candidates
    shared_query_proj: bool = False  # per-layer W_q is the default (brief §4)
    query_batchnorm: bool = False  # PEER/PKM balance trick; config-gated, pilot decides
    gate_norm: str = "softmax"  # "softmax" | "sigmoid_norm" (stub) | "uniform" (hash only)
    hash_seed: int = 0  # hash variant: fixed random balanced assignment
    staged_freeze_tokens: int = 2_000_000_000  # staged variant: router frozen, then joint


@dataclass
class LossConfig:
    lambda_kd: float = 0.9  # plan §12.3 proposed default
    kd_temperature: float = 1.0
    kd_top_k: int = 128  # teacher-cache top-k (plan §12.4)
    # Loss convention pins (amendment 2 §3.2): KD on ALL rows/positions (teacher
    # predictions are well-defined on prompts); CE masked to assistant tokens on
    # chat-templated rows, unmasked on raw-text rows.
    kd_positions: str = "all"
    ce_mask: str = "assistant_on_chat"  # "assistant_on_chat" | "none"
    alpha_lb: float = 1e-2  # pilot sweeps {1e-2, 1e-3} (plan §4.2)
    alpha_z: float = 1e-3
    # -it pair (amendment 2 §1, closes DECISIONS #20): mixed base/it pairing rejected.
    teacher_model: str = "unsloth/gemma-4-E4B-it"
    teacher_revision: str = "main"  # pin by commit hash (amendment 2 §5)


@dataclass
class OptimConfig:
    lr_adapter: float = 3e-4  # A-table + bases
    lr_router: float = 1e-4  # partition moves slower than specialization (plan §4.3)
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    schedule: str = "cosine"  # cosine to final_lr_fraction
    final_lr_fraction: float = 0.10
    warmup_tokens: int = 1_000_000_000


@dataclass
class KDConfig:
    """KD machinery (amendment §4); the loss math itself lives in LossConfig."""

    # "online": teacher resident alongside the student, inline under no_grad
    # (Metal-pilot default via profile overlay). "cache": brief §6, CUDA-phase default.
    # The online path doubles as the live-teacher cache-agreement check.
    mode: str = "cache"
    teacher_quant: bool = False  # gated: logged agreement spot-check vs bf16 teacher first
    tail_mode: str = "renormalize"  # kd_kl_topk pin: "renormalize" | "tail" (amendment §5)
    cache_dir: str | None = None


@dataclass
class DataConfig:
    tokenizer: str = "unsloth/gemma-4-E2B-it"
    tokenizer_revision: str = "main"  # pin by commit hash at C0
    seq_len: int = 4096  # plan §12.5
    primary_dataset: str = "HuggingFaceFW/finepdfs_edu_50BT-dclm_30BT-fineweb_edu_20BT-shuffled"
    primary_revision: str = "main"  # pin by commit hash at C0 (plan §12.8)
    supplement_dataset: str = "QuixiAI/QuixiMath-1B"
    supplement_revision: str = "main"
    supplement_fraction: float = 0.01  # deterministic interleave ratio (plan §12.1)
    # Instruct stream component (amendment 2 §3.1): population, not protection.
    # Dataset name is a USER PIN (dolphin-class expected); loud failure if the
    # fraction is nonzero with no dataset. Target 0.05-0.10 once pinned.
    instruct_dataset: str | None = None
    instruct_revision: str = "main"
    instruct_fraction: float = 0.0
    thinking_mode: bool = False  # phase 1: thinking OFF everywhere (amendment 2 §3.4)
    interleave_seed: int = 0
    packing: str = "concat_chunk"  # concat-and-chunk to seq_len, document boundaries respected
    heldout_manifest: str = "configs/manifests/heldout.json"
    probe_manifest: str = "configs/manifests/probe.json"


_SECTION_TYPES: dict[str, type] = {
    "run": RunConfig,
    "model": ModelConfig,
    "router": RouterConfig,
    "losses": LossConfig,
    "kd": KDConfig,
    "optim": OptimConfig,
    "data": DataConfig,
}

# Profile overlays are machinery only (amendment §4): the same arm file must run under
# any overlay, so an overlay may never touch science (geometry, losses, data, seed,
# token budget). This allowlist is the enforcement.
OVERLAY_ALLOWED_KEYS = frozenset(
    {
        "run.device",
        "run.kernel_backend",
        "run.precision",
        "run.trunk_dtype",
        "run.micro_batch_seqs",
        "run.token_budget_cap",
        "run.telemetry_every_steps",
        "run.telemetry_probe_seqs",
        "run.mps_memory_fraction",
        "run.activation_checkpointing",
        "run.checkpoint_every_steps",
        "run.wandb_enabled",
        "run.wandb_project",
        "kd.mode",
        "kd.teacher_quant",
        "kd.cache_dir",
    }
)


def apply_profile(arm: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Merge a machinery overlay into an arm dict, rejecting science keys."""
    if not isinstance(profile, dict):
        raise ConfigError("profile root must be a mapping")
    merged = {
        section: dict(body) if isinstance(body, dict) else body for section, body in arm.items()
    }
    for section, body in profile.items():
        if not isinstance(body, dict):
            raise ConfigError(f"profile section '{section}' must be a mapping")
        for key, value in body.items():
            path = f"{section}.{key}"
            if path not in OVERLAY_ALLOWED_KEYS:
                raise ConfigError(
                    f"profile overlay may not set '{path}': machinery only; "
                    f"arm identity never forks by platform (amendment §4)"
                )
            merged.setdefault(section, {})[key] = value
    return merged


def _coerce(value: Any, ftype: Any, ctx: str) -> Any:
    origin = get_origin(ftype)
    if origin in (types.UnionType, Union):
        args = get_args(ftype)
        if value is None:
            if type(None) in args:
                return None
            raise ConfigError(f"{ctx}: may not be null")
        non_none = [a for a in args if a is not type(None)]
        return _coerce(value, non_none[0], ctx)
    if origin is list:
        (arg,) = get_args(ftype)
        if not isinstance(value, list):
            raise ConfigError(f"{ctx}: expected a list, got {type(value).__name__}")
        return [_coerce(v, arg, f"{ctx}[]") for v in value]
    if isinstance(value, bool) and ftype is not bool:
        raise ConfigError(f"{ctx}: expected {ftype.__name__}, got a boolean")
    if ftype is float and isinstance(value, int):
        return float(value)
    if ftype is int and isinstance(value, float) and value.is_integer():
        return int(value)
    if ftype in (int, float, str, bool) and not isinstance(value, ftype):
        raise ConfigError(f"{ctx}: expected {ftype.__name__}, got {type(value).__name__}")
    return value


def _section_from_dict(cls: type, data: Any, section: str) -> Any:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"section '{section}' must be a mapping")
    fields = dataclasses.fields(cls)
    known = {f.name for f in fields}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"section '{section}': unknown key(s) {unknown}")
    missing = sorted(
        f.name
        for f in fields
        if f.default is MISSING and f.default_factory is MISSING and f.name not in data
    )
    if missing:
        raise ConfigError(f"section '{section}': missing required key(s) {missing}")
    hints = get_type_hints(cls)
    kwargs = {k: _coerce(v, hints[k], f"{section}.{k}") for k, v in data.items()}
    return cls(**kwargs)


@dataclass
class CambiaConfig:
    run: RunConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    losses: LossConfig = field(default_factory=LossConfig)
    kd: KDConfig = field(default_factory=KDConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    data: DataConfig = field(default_factory=DataConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CambiaConfig:
        if not isinstance(raw, dict):
            raise ConfigError(f"config root must be a mapping, got {type(raw).__name__}")
        unknown = sorted(set(raw) - set(_SECTION_TYPES))
        if unknown:
            raise ConfigError(f"unknown section(s) {unknown}")
        if "run" not in raw:
            raise ConfigError("missing required section 'run'")
        sections = {
            name: _section_from_dict(stype, raw.get(name), name)
            for name, stype in _SECTION_TYPES.items()
        }
        cfg = cls(**sections)
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path, profile: str | Path | None = None) -> CambiaConfig:
        """Load an arm config, optionally merged with a machinery profile overlay."""
        raw = yaml.safe_load(Path(path).read_text())
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: config root must be a mapping")
        if profile is not None:
            overlay = yaml.safe_load(Path(profile).read_text())
            if not isinstance(overlay, dict):
                raise ConfigError(f"{profile}: profile root must be a mapping")
            raw = apply_profile(raw, overlay)
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    def validate(self) -> None:
        kd = self.kd
        m, r, lo, op, da, run = (
            self.model,
            self.router,
            self.losses,
            self.optim,
            self.data,
            self.run,
        )

        def req(cond: bool, msg: str) -> None:
            if not cond:
                raise ConfigError(msg)

        req(m.d_model > 0 and m.d_ff > 0 and m.n_layers > 0, "model geometry must be positive")
        req(0 <= m.n_wide_layers <= m.n_layers, "model.n_wide_layers must be in [0, n_layers]")
        req(m.num_experts >= 1, "model.num_experts must be >= 1")
        req(1 <= m.top_k <= m.num_experts, "model.top_k must be in [1, num_experts]")
        req(m.rank >= 1, "model.rank must be >= 1")
        req(
            m.adapter_init in {"pissa", "covariance"},
            f"model.adapter_init '{m.adapter_init}' not in {{pissa, covariance}}",
        )
        req(m.basis_families >= 1, "model.basis_families must be >= 1")

        req(
            r.variant in {"product_key", "hash", "staged", "none"},
            f"router.variant '{r.variant}' not in {{product_key, hash, staged, none}}",
        )
        if r.variant in {"product_key", "staged"}:
            req(len(r.sub_keys) == 2, "router.sub_keys must be [n1, n2]")
            n1, n2 = r.sub_keys
            req(
                n1 * n2 == m.num_experts,
                f"product-key geometry: sub_keys {n1}x{n2} != num_experts {m.num_experts}",
            )
            req(r.query_dim > 0 and r.query_dim % 2 == 0, "router.query_dim must be even")
            req(
                r.gate_norm in {"softmax", "sigmoid_norm"},
                f"router.gate_norm '{r.gate_norm}' not in {{softmax, sigmoid_norm}}",
            )
            req(
                r.candidate_top_k >= 1 and r.candidate_top_k**2 >= m.top_k,
                "router.candidate_top_k^2 must cover model.top_k",
            )
            req(
                n1 % m.basis_families == 0,
                f"basis-family ladder: sub_keys[0]={n1} must divide by G_b={m.basis_families}",
            )
        elif r.variant == "hash":
            req(r.gate_norm == "uniform", "hash router uses fixed uniform gates (brief §4)")
        elif r.variant == "none":
            req(
                m.num_experts == 1 and m.top_k == 1,
                "router.variant 'none' is the dense-LoRA control: num_experts=1, top_k=1",
            )

        req(0.0 <= lo.lambda_kd <= 1.0, "losses.lambda_kd must be in [0, 1]")
        req(lo.kd_temperature > 0, "losses.kd_temperature must be > 0")
        req(lo.kd_top_k >= 1, "losses.kd_top_k must be >= 1")
        req(lo.alpha_lb >= 0 and lo.alpha_z >= 0, "loss coefficients must be >= 0")

        req(kd.mode in {"online", "cache"}, f"kd.mode '{kd.mode}' not in {{online, cache}}")
        req(
            kd.tail_mode in {"renormalize", "tail"},
            f"kd.tail_mode '{kd.tail_mode}' not in {{renormalize, tail}}",
        )
        req(
            lo.kd_positions == "all",
            "losses.kd_positions is pinned to 'all' (amendment 2 §3.2)",
        )
        req(
            lo.ce_mask in {"assistant_on_chat", "none"},
            f"losses.ce_mask '{lo.ce_mask}' not in {{assistant_on_chat, none}}",
        )

        req(op.lr_adapter > 0 and op.lr_router > 0, "learning rates must be > 0")
        req(
            op.schedule in {"cosine", "constant"},
            f"optim.schedule '{op.schedule}' not in {{cosine, constant}}",
        )
        req(0 < op.final_lr_fraction <= 1, "optim.final_lr_fraction must be in (0, 1]")
        req(
            0 <= op.warmup_tokens < run.token_budget,
            "optim.warmup_tokens must be < run.token_budget",
        )

        req(da.seq_len >= 1, "data.seq_len must be >= 1")
        req(0 <= da.supplement_fraction < 1, "data.supplement_fraction must be in [0, 1)")
        req(0 <= da.instruct_fraction < 1, "data.instruct_fraction must be in [0, 1)")
        req(
            da.instruct_fraction == 0 or bool(da.instruct_dataset),
            "data.instruct_fraction > 0 requires data.instruct_dataset — "
            "USER PIN still open (amendment 2 §3.1)",
        )
        req(
            da.supplement_fraction + da.instruct_fraction < 1,
            "supplement_fraction + instruct_fraction must leave room for the primary stream",
        )
        req(
            da.thinking_mode is False,
            "phase 1 trains and evaluates with thinking mode OFF (amendment 2 §3.4)",
        )
        req(da.packing == "concat_chunk", f"data.packing '{da.packing}' not supported")

        # No CPU device placement anywhere — platform contract (amendment §2).
        req(
            run.device in {"auto", "mps", "cuda"},
            f"run.device '{run.device}' not in {{auto, mps, cuda}}",
        )
        req(
            run.kernel_backend in {"reference", "compile", "metal", "hip"},
            f"run.kernel_backend '{run.kernel_backend}' not in {{reference, compile, metal, hip}}",
        )
        req(
            run.precision in {"bf16", "fp32"},
            f"run.precision '{run.precision}' not in {{bf16, fp32}}",
        )
        req(
            run.trunk_dtype in {"bf16", "fp32"},
            f"run.trunk_dtype '{run.trunk_dtype}' not in {{bf16, fp32}}",
        )
        req(run.token_budget > 0, "run.token_budget must be > 0")
        req(
            run.token_budget_cap is None or run.token_budget_cap > 0,
            "run.token_budget_cap must be > 0 when set",
        )
        req(run.micro_batch_seqs > 0, "run.micro_batch_seqs must be > 0")
        req(
            run.global_batch_tokens > 0 and run.global_batch_tokens % da.seq_len == 0,
            "run.global_batch_tokens must be a positive multiple of data.seq_len",
        )
        req(run.telemetry_every_steps > 0, "run.telemetry_every_steps must be > 0")
        req(run.telemetry_probe_seqs > 0, "run.telemetry_probe_seqs must be > 0")
        req(
            0 < run.mps_memory_fraction <= 1.0,
            "run.mps_memory_fraction must be in (0, 1]",
        )
        req(run.checkpoint_every_steps > 0, "run.checkpoint_every_steps must be > 0")


def estimated_trainable_params(cfg: CambiaConfig) -> dict[str, int]:
    """Config-derived trainable-parameter count (plan §2.2 accounting).

    Used by tests against the plan's numbers and by the stage-2 freeze audit as the
    expected optimizer-visible total. Assumes bias-free projections and per-layer
    sub-key tables; BatchNorm on q adds its affine pair when enabled.
    """
    m, r = cfg.model, cfg.router
    a_table = m.num_experts * m.n_layers * 3 * m.rank * m.rank
    # Per-layer widths: narrow layers at d_ff, wide (double-wide MLP) layers at 2*d_ff.
    narrow = m.n_layers - m.n_wide_layers
    per_rank = 3 * (narrow * (m.d_model + m.d_ff) + m.n_wide_layers * (m.d_model + 2 * m.d_ff))
    bases = per_rank * m.rank * m.basis_families
    if r.variant in {"product_key", "staged"}:
        w_q = r.query_dim * m.d_model * (1 if r.shared_query_proj else m.n_layers)
        keys = m.n_layers * sum(r.sub_keys) * (r.query_dim // 2)
        bn = m.n_layers * 2 * r.query_dim if r.query_batchnorm else 0
        router = w_q + keys + bn
    else:
        router = 0
    total = a_table + bases + router
    return {"a_table": a_table, "bases": bases, "router": router, "total": total}
