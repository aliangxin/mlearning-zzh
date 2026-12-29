from pathlib import Path

import pytest
import yaml

from fabric_defect.config import (
    ConfigError,
    config_from_mapping,
    config_to_dict,
    load_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_demo_config_loads_and_round_trips():
    config = load_config(PROJECT_ROOT / "configs" / "demo.yaml")

    assert config.features == ("glcm", "lbp")
    assert config.classifier.name == "svm"
    assert config.preprocessing.image_size == (64, 64)
    assert config.data.test_manifest is not None

    mapping = config_to_dict(config)
    assert mapping["preprocessing"]["image_size"] == [64, 64]
    assert config_from_mapping(mapping) == config


def test_baseline_config_is_valid():
    config = load_config(PROJECT_ROOT / "configs" / "baseline.yaml")

    assert config.features == ("glcm", "lbp")
    assert config.preprocessing.image_size == (128, 128)
    assert config.data.train_manifest == "data/splits/train.csv"


def _base_mapping() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "configs" / "demo.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("features", None, ["unknown"], "不支持的 feature"),
        ("classifier", "name", "unknown", "classifier.name 不受支持"),
        ("preprocessing", "enhancement", "sharpen", "enhancement 不受支持"),
        ("preprocessing", "image_size", [0, 64], "image_size"),
        ("seed", None, -1, "seed"),
    ],
)
def test_invalid_config_values_are_rejected(section, key, value, message):
    raw = _base_mapping()
    if key is None:
        raw[section] = value
    else:
        raw[section][key] = value

    with pytest.raises(ConfigError, match=message):
        config_from_mapping(raw)


def test_unknown_top_level_key_is_rejected():
    raw = _base_mapping()
    raw["sede"] = 123

    with pytest.raises(ConfigError, match="未知字段"):
        config_from_mapping(raw)


def test_missing_required_section_is_rejected():
    raw = _base_mapping()
    del raw["data"]

    with pytest.raises(ConfigError, match="缺少 data"):
        config_from_mapping(raw)
