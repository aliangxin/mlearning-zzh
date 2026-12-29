import numpy as np
import pytest

from fabric_defect.config import PreprocessingConfig
from fabric_defect.features import (
    extract_features,
    extract_glcm,
    extract_hog,
    extract_lbp,
    preprocess_image,
)


@pytest.fixture
def texture() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, size=(48, 48), dtype=np.uint8)


def test_glcm_and_lbp_have_fixed_dimensions(texture):
    assert extract_glcm(texture).shape == (20,)
    assert extract_lbp(texture).shape == (10,)


def test_hog_is_deterministic(texture):
    first = extract_hog(texture)
    second = extract_hog(texture)

    assert first.ndim == 1
    assert first.size > 0
    assert np.allclose(first, second)


def test_combined_features_equal_concatenation(texture):
    combined = extract_features(texture, ["glcm", "lbp", "hog"])

    expected = np.concatenate([extract_glcm(texture), extract_lbp(texture), extract_hog(texture)])
    assert np.allclose(combined, expected)


def test_constant_image_produces_finite_features():
    constant = np.full((32, 32), 127, dtype=np.uint8)

    features = extract_features(constant, ["glcm", "lbp", "hog"])

    assert features.ndim == 1
    assert np.all(np.isfinite(features))


def test_unknown_feature_is_rejected(texture):
    with pytest.raises(ValueError, match="未知特征"):
        extract_features(texture, ["glcm", "unknown"])


def test_preprocessing_resizes_and_can_apply_clahe(texture):
    plain = preprocess_image(texture, PreprocessingConfig(image_size=(32, 40)))
    enhanced = preprocess_image(
        texture,
        PreprocessingConfig(image_size=(32, 40), enhancement="clahe"),
    )

    assert plain.shape == (32, 40)
    assert plain.dtype == np.uint8
    assert enhanced.shape == (32, 40)
    assert not np.array_equal(plain, enhanced)
