"""训练与评估流水线。"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from . import __version__
from .config import (
    ExperimentConfig,
    config_from_mapping,
    config_to_dict,
    load_config,
    save_config,
)
from .constants import LABELS, POSITIVE_LABEL
from .data import ImageRecord, load_manifest, read_grayscale_image
from .evaluation import binary_classification_metrics
from .features import extract_features, preprocess_image
from .models import build_classifier

BUNDLE_FORMAT_VERSION = 1


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def build_feature_matrix(
    records: list[ImageRecord],
    image_dir: str | Path,
    config: ExperimentConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """逐张读取图像并提取特征，返回 (X, y)。"""

    if not records:
        raise ValueError("数据清单不能为空。")
    rows: list[np.ndarray] = []
    labels: list[str] = []
    base_dir = Path(image_dir)
    for record in records:
        image = read_grayscale_image(base_dir / record.relative_path)
        processed = preprocess_image(image, config.preprocessing)
        rows.append(extract_features(processed, config.features))
        labels.append(record.label)
    return np.vstack(rows), np.asarray(labels)


def _positive_scores(model: Any, features: np.ndarray) -> np.ndarray | None:
    if not hasattr(model, "predict_proba"):
        return None
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    classes = list(model.classes_)
    if POSITIVE_LABEL not in classes:
        return None
    return probabilities[:, classes.index(POSITIVE_LABEL)]


def _predict_and_score(
    model: Any,
    features: np.ndarray,
    labels: np.ndarray,
) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    predictions = model.predict(features)
    scores = _positive_scores(model, features)
    elapsed = time.perf_counter() - started
    return binary_classification_metrics(labels.tolist(), predictions.tolist(), scores), elapsed


def train_experiment(config: ExperimentConfig, output_dir: str | Path) -> dict[str, Any]:
    """在训练集上拟合，只在验证集上评估；测试集留给 evaluate_model。"""

    output_path = Path(output_dir)
    train_records = load_manifest(config.data.train_manifest)
    val_records = load_manifest(config.data.val_manifest)

    train_features, train_labels = build_feature_matrix(
        train_records, config.data.image_dir, config
    )
    val_features, val_labels = build_feature_matrix(val_records, config.data.image_dir, config)

    missing_classes = [label for label in LABELS if label not in set(train_labels.tolist())]
    if missing_classes:
        raise ValueError(f"训练集必须同时包含 normal 和 defect；缺少：{', '.join(missing_classes)}")

    model = build_classifier(config.classifier, config.seed)
    started = time.perf_counter()
    model.fit(train_features, train_labels)
    train_seconds = time.perf_counter() - started

    validation_metrics, validation_seconds = _predict_and_score(model, val_features, val_labels)

    output_path.mkdir(parents=True, exist_ok=True)
    model_path = output_path / "model.joblib"
    metrics_path = output_path / "metrics.json"
    config_path = output_path / "config.yaml"

    bundle = {
        "format_version": BUNDLE_FORMAT_VERSION,
        "package_version": __version__,
        "config": config_to_dict(config),
        "classifier": model,
        "labels": list(LABELS),
    }
    joblib.dump(bundle, model_path)
    save_config(config, config_path)
    metrics = {
        "created_at": datetime.now(UTC).isoformat(),
        "package_version": __version__,
        "seed": config.seed,
        "classifier": config.classifier.name,
        "features": list(config.features),
        "feature_dim": int(train_features.shape[1]),
        "train_size": len(train_records),
        "val_size": len(val_records),
        "train_seconds": train_seconds,
        "validation_inference_seconds": validation_seconds,
        "validation": validation_metrics,
    }
    _write_json(metrics_path, metrics)
    return {
        "metrics": metrics,
        "artifacts": {
            "model": str(model_path),
            "metrics": str(metrics_path),
            "config": str(config_path),
        },
    }


def evaluate_model(
    model_path: str | Path,
    manifest_path: str | Path | None = None,
    image_dir: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """加载已训练模型并在指定清单上评估，默认使用保存配置中的测试清单。"""

    bundle_path = Path(model_path)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"找不到模型文件：{bundle_path}")
    bundle = joblib.load(bundle_path)
    if not isinstance(bundle, dict) or bundle.get("format_version") != BUNDLE_FORMAT_VERSION:
        raise ValueError(f"不支持的模型文件格式：{bundle_path}")

    config = config_from_mapping(bundle["config"])
    selected_manifest = manifest_path or config.data.test_manifest
    if selected_manifest is None:
        raise ValueError("未提供 manifest，且模型保存的配置中没有 test_manifest。")
    selected_image_dir = image_dir or config.data.image_dir

    records = load_manifest(selected_manifest)
    features, labels = build_feature_matrix(records, selected_image_dir, config)
    metrics, inference_seconds = _predict_and_score(bundle["classifier"], features, labels)
    result = {
        "manifest": str(selected_manifest),
        "image_dir": str(selected_image_dir),
        "size": len(records),
        "inference_seconds": inference_seconds,
        "metrics": metrics,
    }
    if output_path is not None:
        output = Path(output_path)
        _write_json(output, result)
        result["output"] = str(output)
    return result


def train_from_config(config_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    return train_experiment(load_config(config_path), output_dir)
