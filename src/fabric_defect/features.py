"""确定性图像预处理与纹理特征提取。"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

from .config import PreprocessingConfig

FeatureExtractor = Callable[[np.ndarray], np.ndarray]


def preprocess_image(image: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    """缩放到固定尺寸，并按配置应用 CLAHE。"""

    if image.ndim != 2:
        raise ValueError(f"期望单通道灰度图，实际 shape={image.shape}")
    target_height, target_width = config.image_size
    height, width = image.shape
    if (height, width) != (target_height, target_width):
        shrink = target_height < height or target_width < width
        interpolation = cv2.INTER_AREA if shrink else cv2.INTER_LINEAR
        image = cv2.resize(image, (target_width, target_height), interpolation=interpolation)
    if config.enhancement == "clahe":
        clahe = cv2.createCLAHE(
            clipLimit=float(config.clahe_clip_limit),
            tileGridSize=(config.clahe_tile_size, config.clahe_tile_size),
        )
        image = clahe.apply(image)
    return image


def extract_glcm(
    image: np.ndarray,
    *,
    levels: int = 32,
    distances: tuple[int, ...] = (1,),
    angles: tuple[float, ...] = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
) -> np.ndarray:
    """灰度共生矩阵的对比度、相异性、同质性、能量和相关性。"""

    quantized = (image.astype(np.float32) * (levels / 256.0)).astype(np.uint8)
    quantized = np.clip(quantized, 0, levels - 1)
    matrix = graycomatrix(
        quantized,
        distances=list(distances),
        angles=list(angles),
        levels=levels,
        symmetric=True,
        normed=True,
    )
    properties = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        parts = [
            np.asarray(graycoprops(matrix, prop), dtype=np.float64).ravel() for prop in properties
        ]
    return np.concatenate(parts)


def extract_lbp(
    image: np.ndarray,
    *,
    points: int = 8,
    radius: float = 1.0,
) -> np.ndarray:
    """均匀 LBP 的归一化直方图。"""

    codes = local_binary_pattern(image, points, radius, method="uniform").astype(np.int64)
    histogram = np.bincount(codes.ravel(), minlength=points + 2).astype(np.float64)
    total = histogram.sum()
    if total > 0:
        histogram /= total
    return histogram


def extract_hog(
    image: np.ndarray,
    *,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (8, 8),
    cells_per_block: tuple[int, int] = (2, 2),
) -> np.ndarray:
    """方向梯度直方图特征向量。"""

    return np.asarray(
        hog(
            image,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            block_norm="L2-Hys",
            feature_vector=True,
        ),
        dtype=np.float64,
    )


FEATURE_EXTRACTORS: dict[str, FeatureExtractor] = {
    "glcm": extract_glcm,
    "lbp": extract_lbp,
    "hog": extract_hog,
}


def extract_features(image: np.ndarray, feature_names: Sequence[str]) -> np.ndarray:
    """按配置顺序拼接特征，返回有限值的一维 float64 向量。"""

    if image.ndim != 2:
        raise ValueError(f"期望单通道灰度图，实际 shape={image.shape}")
    if not feature_names:
        raise ValueError("至少需要选择一种特征。")
    vectors: list[np.ndarray] = []
    for name in feature_names:
        if name not in FEATURE_EXTRACTORS:
            raise ValueError(f"未知特征 {name!r}；可选值：{', '.join(FEATURE_EXTRACTORS)}")
        vector = np.asarray(FEATURE_EXTRACTORS[name](image), dtype=np.float64)
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError(f"特征 {name!r} 未返回非空一维向量。")
        vectors.append(np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0))
    return np.concatenate(vectors)
