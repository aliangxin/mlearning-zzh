"""YAML 实验配置的加载、校验与序列化。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .constants import (
    SUPPORTED_CLASSIFIERS,
    SUPPORTED_ENHANCEMENTS,
    SUPPORTED_FEATURES,
)


class ConfigError(ValueError):
    """配置缺失、类型错误或包含不支持的选项。"""


def _as_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{name} 必须是键值映射（mapping）。")
    return value


def _reject_unknown_keys(mapping: dict[str, Any], allowed: set[str], section: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ConfigError(f"{section} 包含未知字段：{', '.join(unknown)}")


def _non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} 必须是非空字符串。")
    return value.strip()


@dataclass(frozen=True)
class DataConfig:
    """数据目录和固定划分文件路径（相对路径以运行命令时的当前目录为准）。"""

    image_dir: str
    train_manifest: str
    val_manifest: str
    test_manifest: str | None = None

    def __post_init__(self) -> None:
        for name in ("image_dir", "train_manifest", "val_manifest"):
            _non_empty_string(getattr(self, name), f"data.{name}")
        if self.test_manifest is not None:
            _non_empty_string(self.test_manifest, "data.test_manifest")


@dataclass(frozen=True)
class PreprocessingConfig:
    """所有数据集都必须使用的确定性预处理。"""

    image_size: tuple[int, int] = (128, 128)
    enhancement: str = "none"
    clahe_clip_limit: float = 2.0
    clahe_tile_size: int = 8

    def __post_init__(self) -> None:
        if (
            not isinstance(self.image_size, tuple)
            or len(self.image_size) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in self.image_size)
        ):
            raise ConfigError("preprocessing.image_size 必须是两个正整数 [height, width]。")
        if self.enhancement not in SUPPORTED_ENHANCEMENTS:
            raise ConfigError(
                "preprocessing.enhancement 不受支持："
                f"{self.enhancement!r}；可选值：{', '.join(SUPPORTED_ENHANCEMENTS)}"
            )
        if (
            isinstance(self.clahe_clip_limit, bool)
            or not isinstance(self.clahe_clip_limit, (int, float))
            or self.clahe_clip_limit <= 0
        ):
            raise ConfigError("preprocessing.clahe_clip_limit 必须大于 0。")
        if (
            isinstance(self.clahe_tile_size, bool)
            or not isinstance(self.clahe_tile_size, int)
            or self.clahe_tile_size <= 0
        ):
            raise ConfigError("preprocessing.clahe_tile_size 必须是正整数。")


@dataclass(frozen=True)
class ClassifierConfig:
    """分类器名称及其透传给 scikit-learn 的参数。"""

    name: str = "svm"
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.name not in SUPPORTED_CLASSIFIERS:
            raise ConfigError(
                f"classifier.name 不受支持：{self.name!r}；"
                f"可选值：{', '.join(SUPPORTED_CLASSIFIERS)}"
            )
        if not isinstance(self.params, dict):
            raise ConfigError("classifier.params 必须是键值映射。")


@dataclass(frozen=True)
class ExperimentConfig:
    """一次二分类实验的完整配置。"""

    data: DataConfig
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    features: tuple[str, ...] = ("glcm", "lbp")
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    seed: int = 42

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ConfigError("seed 必须是非负整数。")
        if not isinstance(self.features, tuple) or not self.features:
            raise ConfigError("features 必须是非空列表。")
        if len(set(self.features)) != len(self.features):
            raise ConfigError("features 不能包含重复项。")
        for feature in self.features:
            if not isinstance(feature, str) or feature not in SUPPORTED_FEATURES:
                raise ConfigError(
                    f"不支持的 feature：{feature!r}；可选值：{', '.join(SUPPORTED_FEATURES)}"
                )


def preprocessing_from_mapping(raw: Any) -> PreprocessingConfig:
    mapping = _as_mapping(raw, "preprocessing")
    _reject_unknown_keys(
        mapping,
        {"image_size", "enhancement", "clahe_clip_limit", "clahe_tile_size"},
        "preprocessing",
    )
    size = mapping.get("image_size", [128, 128])
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise ConfigError("preprocessing.image_size 必须是两个正整数 [height, width]。")
    enhancement = mapping.get("enhancement", "none")
    if not isinstance(enhancement, str):
        raise ConfigError("preprocessing.enhancement 必须是字符串。")
    return PreprocessingConfig(
        image_size=(size[0], size[1]),
        enhancement=enhancement,
        clahe_clip_limit=mapping.get("clahe_clip_limit", 2.0),
        clahe_tile_size=mapping.get("clahe_tile_size", 8),
    )


def config_from_mapping(raw: Any) -> ExperimentConfig:
    mapping = _as_mapping(raw, "config")
    _reject_unknown_keys(
        mapping,
        {"seed", "data", "preprocessing", "features", "classifier"},
        "config",
    )
    if "data" not in mapping:
        raise ConfigError("config 缺少 data 字段。")
    if "classifier" not in mapping:
        raise ConfigError("config 缺少 classifier 字段。")

    data_raw = _as_mapping(mapping["data"], "data")
    _reject_unknown_keys(
        data_raw,
        {"image_dir", "train_manifest", "val_manifest", "test_manifest"},
        "data",
    )
    for required in ("image_dir", "train_manifest", "val_manifest"):
        if required not in data_raw:
            raise ConfigError(f"data 缺少 {required} 字段。")
    data = DataConfig(
        image_dir=_non_empty_string(data_raw["image_dir"], "data.image_dir"),
        train_manifest=_non_empty_string(data_raw["train_manifest"], "data.train_manifest"),
        val_manifest=_non_empty_string(data_raw["val_manifest"], "data.val_manifest"),
        test_manifest=(
            _non_empty_string(data_raw["test_manifest"], "data.test_manifest")
            if data_raw.get("test_manifest") is not None
            else None
        ),
    )

    preprocessing = preprocessing_from_mapping(mapping.get("preprocessing", {}))

    features_raw = mapping.get("features", ["glcm", "lbp"])
    if not isinstance(features_raw, list) or not all(
        isinstance(item, str) for item in features_raw
    ):
        raise ConfigError("features 必须是字符串列表。")
    features = tuple(features_raw)

    classifier_raw = _as_mapping(mapping["classifier"], "classifier")
    _reject_unknown_keys(classifier_raw, {"name", "params"}, "classifier")
    if "name" not in classifier_raw:
        raise ConfigError("classifier 缺少 name 字段。")
    classifier = ClassifierConfig(
        name=_non_empty_string(classifier_raw["name"], "classifier.name"),
        params=_as_mapping(classifier_raw.get("params", {}), "classifier.params"),
    )

    seed = mapping.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigError("seed 必须是非负整数。")
    return ExperimentConfig(
        data=data,
        preprocessing=preprocessing,
        features=features,
        classifier=classifier,
        seed=seed,
    )


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"找不到配置文件：{config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"配置文件 YAML 解析失败：{config_path}") from exc
    return config_from_mapping(raw)


def config_to_dict(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "seed": config.seed,
        "data": {
            "image_dir": config.data.image_dir,
            "train_manifest": config.data.train_manifest,
            "val_manifest": config.data.val_manifest,
            "test_manifest": config.data.test_manifest,
        },
        "preprocessing": {
            "image_size": list(config.preprocessing.image_size),
            "enhancement": config.preprocessing.enhancement,
            "clahe_clip_limit": config.preprocessing.clahe_clip_limit,
            "clahe_tile_size": config.preprocessing.clahe_tile_size,
        },
        "features": list(config.features),
        "classifier": {
            "name": config.classifier.name,
            "params": dict(config.classifier.params),
        },
    }


def save_config(config: ExperimentConfig, path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(
        config_to_dict(config),
        allow_unicode=True,
        sort_keys=False,
    )
    output_path.write_text(text, encoding="utf-8")
    return output_path
