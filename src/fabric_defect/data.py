"""数据清单解析与图像读写。"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .constants import LABELS


class DataFormatError(ValueError):
    """清单列缺失、标签非法或图像无法读取。"""


@dataclass(frozen=True)
class ImageRecord:
    relative_path: str
    label: str
    group_id: str


def load_manifest(manifest_path: str | Path) -> list[ImageRecord]:
    """读取包含 relative_path、label、group_id 的 CSV 清单。"""

    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到数据清单：{path}")

    records: list[ImageRecord] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise DataFormatError(f"数据清单为空或缺少表头：{path}")
        missing = {"relative_path", "label"} - set(reader.fieldnames)
        if missing:
            raise DataFormatError(f"数据清单缺少列 {', '.join(sorted(missing))}：{path}")
        for line_no, row in enumerate(reader, start=2):
            relative_path = (row.get("relative_path") or "").strip()
            label = (row.get("label") or "").strip()
            if not relative_path:
                raise DataFormatError(f"{path}:{line_no}: relative_path 为空。")
            if Path(relative_path).is_absolute():
                raise DataFormatError(
                    f"{path}:{line_no}: relative_path 必须是相对 image_dir 的路径。"
                )
            if label not in LABELS:
                raise DataFormatError(
                    f"{path}:{line_no}: 非法标签 {label!r}；可选值：{', '.join(LABELS)}"
                )
            group_id = (row.get("group_id") or "").strip()
            if not group_id:
                group_id = Path(relative_path).with_suffix("").as_posix()
            records.append(ImageRecord(relative_path, label, group_id))

    if not records:
        raise DataFormatError(f"数据清单没有样本：{path}")
    return records


def read_grayscale_image(path: str | Path) -> np.ndarray:
    """读取单通道灰度图，兼容含中文的 Windows 路径。"""

    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"找不到图像：{image_path}")
    buffer = np.fromfile(image_path, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise DataFormatError(f"无法解码图像：{image_path}")
    return image


def write_png(path: str | Path, image: np.ndarray) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise DataFormatError(f"PNG 编码失败：{output_path}")
    encoded.tofile(str(output_path))
    return output_path
