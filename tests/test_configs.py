"""Stage-1 config-schema tests: every shipped arm config loads and validates, the
primary's parameter accounting matches plan §2.2, and schema errors are loud."""

from pathlib import Path

import pytest
import yaml

from cambia.config import CambiaConfig, ConfigError, estimated_trainable_params

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
CONFIG_FILES = sorted(CONFIG_DIR.rglob("*.yaml"))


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
    }
    assert expected <= names, f"missing arm configs: {expected - names}"


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda p: p.stem)
def test_loads_and_validates(path):
    cfg = CambiaConfig.from_yaml(path)
    assert cfg.run.run_name


def test_primary_matches_plan():
    cfg = _load("cambia_primary")
    m = cfg.model
    assert (m.num_experts, m.top_k, m.rank) == (2048, 8, 16)
    parts = estimated_trainable_params(cfg)
    assert parts["a_table"] == 55_050_240  # plan §2.2
    assert parts["bases"] == 12_902_400  # plan §2.2
    assert parts["router"] == 14_192_640  # 35 * (256*1536 + (32+64)*128); see DECISIONS.md #7
    # Freeze-audit band (brief §1.1) applies to the budget-matched arms.
    assert 60e6 < parts["total"] < 100e6


def test_lora_control_is_dense_and_budget_matched():
    cfg = _load("lora_control")
    assert cfg.router.variant == "none"
    m = cfg.model
    assert (m.num_experts, m.top_k, m.rank) == (1, 1, 102)
    parts = estimated_trainable_params(cfg)
    assert parts["router"] == 0
    assert 60e6 < parts["total"] < 100e6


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
