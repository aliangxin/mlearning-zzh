"""生成用于冒烟测试和流程演示的合成纹理图像。"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from .constants import LABELS
from .data import write_png


def _normal_image(rng: np.random.Generator, size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    period = max(4.0, size / 8.0)
    phase_x, phase_y = rng.uniform(0.0, 2.0 * np.pi, size=2)
    weave = 11.0 * np.sin(2.0 * np.pi * xx / period + phase_x)
    weave += 8.0 * np.sin(2.0 * np.pi * yy / (period * 0.8) + phase_y)
    brightness = rng.uniform(120.0, 175.0)
    noise = rng.normal(0.0, 4.0, size=(size, size))
    return np.clip(brightness + weave + noise, 0, 255).astype(np.uint8)


def _add_defect(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    size = image.shape[0]
    output = image.copy()
    kind = int(rng.integers(0, 3))
    intensity = int(rng.choice([55, 215]))

    if kind == 0:
        x1 = int(rng.integers(0, max(2, size // 3)))
        y1 = int(rng.integers(max(2, size // 5), max(3, 4 * size // 5)))
        x2 = int(rng.integers(max(3, 2 * size // 3), size))
        y2 = int(rng.integers(max(2, size // 5), max(3, 4 * size // 5)))
        thickness = int(rng.integers(2, max(3, size // 20) + 1))
        cv2.line(output, (x1, y1), (x2, y2), intensity, thickness)
    elif kind == 1:
        center = (
            int(rng.integers(size // 4, 3 * size // 4)),
            int(rng.integers(size // 4, 3 * size // 4)),
        )
        radius = int(rng.integers(max(2, size // 12), max(3, size // 6) + 1))
        cv2.circle(output, center, radius, intensity, -1)
    else:
        width = max(3, size // 5)
        height = max(3, size // 6)
        x1 = int(rng.integers(size // 5, max(2, 4 * size // 5 - width)))
        y1 = int(rng.integers(size // 5, max(2, 4 * size // 5 - height)))
        cv2.rectangle(output, (x1, y1), (x1 + width, y1 + height), intensity, -1)

    return cv2.GaussianBlur(output, (3, 3), 0)


def generate_demo_dataset(
    output_dir: str | Path,
    *,
    train_per_class: int = 24,
    val_per_class: int = 8,
    test_per_class: int = 8,
    image_size: int = 64,
    seed: int = 42,
) -> dict[str, object]:
    """生成两类合成图像和固定划分，用于在真实数据集就绪前验证完整流程。"""

    counts = {
        "train": train_per_class,
        "val": val_per_class,
        "test": test_per_class,
    }
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in counts.values()
    ):
        raise ValueError("每个划分、每个类别的样本数必须是正整数。")
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 24:
        raise ValueError("image_size 必须是不小于 24 的整数。")

    rng = np.random.default_rng(seed)
    root = Path(output_dir)
    images_dir = root / "images"
    splits_dir = root / "splits"
    images_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    for split, per_class in counts.items():
        rows: list[dict[str, str]] = []
        for label in LABELS:
            for index in range(per_class):
                image = _normal_image(rng, image_size)
                if label == "defect":
                    image = _add_defect(image, rng)
                group_id = f"demo_{split}_{label}_{index:03d}"
                relative_path = Path(split) / f"{label}_{index:03d}.png"
                write_png(images_dir / relative_path, image)
                rows.append(
                    {
                        "relative_path": relative_path.as_posix(),
                        "label": label,
                        "group_id": group_id,
                    }
                )
        manifest_path = splits_dir / f"{split}.csv"
        with manifest_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["relative_path", "label", "group_id"],
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)

    return {
        "image_dir": str(images_dir),
        "manifest_dir": str(splits_dir),
        "counts": {split: per_class * len(LABELS) for split, per_class in counts.items()},
        "image_size": image_size,
        "seed": seed,
    }
