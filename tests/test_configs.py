"""Stage-1 config-schema tests: every shipped arm config loads and validates, the
primary's parameter accounting matches plan §2.2, and schema errors are loud."""

from pathlib import Path

import pytest
import yaml

from cambia.config import (
    CambiaConfig,
    ConfigError,
    apply_profile,
    estimated_trainable_params,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
PROFILE_DIR = Path(__file__).resolve().parents[1] / "profiles"
# configs/deferred/ holds registered-but-deferred arms (different model families);
# they are documentation, not schema-valid configs (amendment 2 §4).
CONFIG_FILES = sorted(p for p in CONFIG_DIR.rglob("*.yaml") if "deferred" not in p.parts)
PROFILE_FILES = sorted(PROFILE_DIR.glob("*.yaml"))


def _load(name: str) -> CambiaConfig:
    matches = [p for p in CONFIG_FILES if p.stem == name]
    assert len(matches) == 1, f"expected exactly one config named {name}"
    return CambiaConfig.from_yaml(matches[0])


def test_expected_arms_present():
    names = {p.stem for p in CONFIG_FILES}
    expected = {
        "cambia_primary",
        "lora_control",
        "hash_router",
        "staged",
        "smoke_100m",
        "nr16x8",
        "nr4x32",
        "e256",
        "e16384",
        "mix_ablation",
        "gb4",
        "gb8",
    }
    assert expected <= names, f"missing arm configs: {expected - names}"
    assert {p.stem for p in PROFILE_FILES} >= {"metal_pilot", "cuda_node"}


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda p: p.stem)
def test_loads_and_validates(path):
    cfg = CambiaConfig.from_yaml(path)
    assert cfg.run.run_name


def test_primary_matches_plan():
    cfg = _load("cambia_primary")
    m = cfg.model
    assert (m.num_experts, m.top_k, m.rank) == (2048, 8, 16)
    parts = estimated_trainable_params(cfg)
    assert parts["a_table"] == 55_050_240  # plan §2.2 (r x r cores: unaffected by width)
    # Bases repriced by the double-wide-MLP finding (DECISIONS #30): 15 layers at
    # d_ff=6144, 20 at 12288 -> 3*16*(15*7680 + 20*13824). Plan §2.2 said 12,902,400.
    assert parts["bases"] == 18_800_640
    assert parts["router"] == 14_192_640  # 35 * (256*1536 + (32+64)*128); see DECISIONS.md #7
    assert parts["total"] == 88_043_520
    # Freeze-audit band (brief §1.1) applies to the budget-matched arms.
    assert 60e6 < parts["total"] < 100e6


def test_lora_control_is_dense_and_budget_matched():
    cfg = _load("lora_control")
    assert cfg.router.variant == "none"
    m = cfg.model
    assert (m.num_experts, m.top_k, m.rank) == (1, 1, 74)  # re-derived, DECISIONS #13/#30
    parts = estimated_trainable_params(cfg)
    assert parts["router"] == 0
    assert parts["total"] == 87_527_940
    primary_total = estimated_trainable_params(_load("cambia_primary"))["total"]
    assert abs(parts["total"] - primary_total) / primary_total < 0.02  # amendment §1.1


def test_gb_ladder_costs_match_amendment():
    shared = estimated_trainable_params(_load("cambia_primary"))["bases"]
    # Deltas repriced by DECISIONS #30 (amendment 2's +38.7M/+90.3M used plan widths).
    for gb, extra in ((4, 56_401_920), (8, 131_604_480)):
        cfg = _load(f"gb{gb}")
        assert cfg.model.basis_families == gb
        assert cfg.run.token_budget == 30_000_000_000  # matched data, not matched params
        assert estimated_trainable_params(cfg)["bases"] - shared == extra


def test_hash_router_has_no_router_params():
    cfg = _load("hash_router")
    assert cfg.router.variant == "hash"
    assert cfg.router.gate_norm == "uniform"
    assert estimated_trainable_params(cfg)["router"] == 0


def test_e_sweep_geometry():
    assert estimated_trainable_params(_load("e256"))["a_table"] == 256 * 35 * 3 * 16 * 16
    cfg = _load("e16384")
    assert cfg.router.sub_keys == [128, 128]


def _primary_dict() -> dict:
    return yaml.safe_load((CONFIG_DIR / "cambia_primary.yaml").read_text())


def test_unknown_key_rejected():
    raw = _primary_dict()
    raw["losses"]["lambda_kdd"] = 0.5  # typo must be loud, not silently ignored
    with pytest.raises(ConfigError, match="lambda_kdd"):
        CambiaConfig.from_dict(raw)


def test_missing_run_name_rejected():
    raw = _primary_dict()
    del raw["run"]["run_name"]
    with pytest.raises(ConfigError, match="run_name"):
        CambiaConfig.from_dict(raw)


def test_product_key_geometry_enforced():
    raw = _primary_dict()
    raw["router"]["sub_keys"] = [32, 32]  # 1024 != E=2048
    with pytest.raises(ConfigError, match="product-key geometry"):
        CambiaConfig.from_dict(raw)


def test_lora_control_shape_enforced():
    raw = _primary_dict()
    raw["router"]["variant"] = "none"  # E=2048 makes no sense without a router
    with pytest.raises(ConfigError, match="dense-LoRA control"):
        CambiaConfig.from_dict(raw)


def test_batch_divisibility_enforced():
    raw = _primary_dict()
    raw["run"]["global_batch_tokens"] = 4_000_000  # not a multiple of 4096
    with pytest.raises(ConfigError, match="multiple of data.seq_len"):
        CambiaConfig.from_dict(raw)


def test_yaml_roundtrip(tmp_path):
    cfg = _load("cambia_primary")
    out = tmp_path / "roundtrip.yaml"
    cfg.to_yaml(out)
    assert CambiaConfig.from_yaml(out) == cfg


def test_cpu_device_rejected():
    raw = _primary_dict()
    raw["run"]["device"] = "cpu"  # platform contract: no CPU placement (amendment §2)
    with pytest.raises(ConfigError, match="device"):
        CambiaConfig.from_dict(raw)


@pytest.mark.parametrize("arm", ["cambia_primary", "lora_control", "smoke_100m"])
@pytest.mark.parametrize("profile", ["metal_pilot", "cuda_node"])
def test_every_arm_runs_under_every_profile(arm, profile):
    (arm_path,) = [p for p in CONFIG_FILES if p.stem == arm]
    cfg = CambiaConfig.from_yaml(arm_path, profile=PROFILE_DIR / f"{profile}.yaml")
    assert cfg.run.device in {"mps", "cuda"}


def test_metal_pilot_profile_machinery():
    (arm_path,) = [p for p in CONFIG_FILES if p.stem == "cambia_primary"]
    cfg = CambiaConfig.from_yaml(arm_path, profile=PROFILE_DIR / "metal_pilot.yaml")
    assert cfg.run.device == "mps"
    assert cfg.kd.mode == "online"
    assert cfg.run.effective_token_budget() == 2_000_000_000  # capped, science untouched
    assert cfg.run.token_budget == 100_000_000_000


def test_profile_may_not_touch_science():
    raw = _primary_dict()
    with pytest.raises(ConfigError, match="machinery only"):
        apply_profile(raw, {"model": {"rank": 32}})
    with pytest.raises(ConfigError, match="machinery only"):
        apply_profile(raw, {"run": {"token_budget": 1}})
    with pytest.raises(ConfigError, match="machinery only"):
        apply_profile(raw, {"kd": {"tail_mode": "tail"}})


def test_kd_pins():
    cfg = _load("cambia_primary")
    assert cfg.kd.tail_mode == "renormalize"  # kd_kl_topk pin (brief §6, amendment §5)
    assert cfg.kd.mode == "cache"  # schema default; metal_pilot overlays online
    assert cfg.kd.teacher_quant is False  # gated on the agreement spot-check


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda p: p.stem)
def test_amendment2_pins_every_arm(path):
    cfg = CambiaConfig.from_yaml(path)
    # The -it pair (amendment 2 §1) at pinned commit hashes (amendment 2 §5).
    assert cfg.model.base_model == "unsloth/gemma-4-E2B-it"
    assert cfg.losses.teacher_model == "unsloth/gemma-4-E4B-it"
    for rev in (
        cfg.model.base_revision,
        cfg.data.tokenizer_revision,
        cfg.losses.teacher_revision,
        cfg.data.primary_revision,
        cfg.data.supplement_revision,
    ):
        assert rev != "main" and len(rev) == 40, f"unpinned revision in {path.stem}"
    # Loss convention + thinking-mode pins (amendment 2 §3).
    assert cfg.losses.kd_positions == "all"
    assert cfg.losses.ce_mask == "assistant_on_chat"
    assert cfg.data.thinking_mode is False


def test_instruct_pin_guard():
    raw = _primary_dict()
    raw["data"]["instruct_fraction"] = 0.05  # nonzero without a dataset: open user pin
    with pytest.raises(ConfigError, match="instruct_dataset"):
        CambiaConfig.from_dict(raw)
    raw["data"]["instruct_dataset"] = "QuixiAI/some-dolphin-set"
    assert CambiaConfig.from_dict(raw).data.instruct_fraction == 0.05


def test_thinking_mode_has_teeth():
    raw = _primary_dict()
    raw["data"]["thinking_mode"] = True  # phase 1: no config may turn it on
    with pytest.raises(ConfigError, match="thinking mode"):
        CambiaConfig.from_dict(raw)


def test_deferred_upcycle_stub_registered():
    stub = CONFIG_DIR / "deferred" / "upcycle_control.yaml"
    body = yaml.safe_load(stub.read_text())
    assert body["deferred"] is True and body["platform"] == "cuda"  # P-3 comparator (b)
