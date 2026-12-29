import numpy as np
import pytest

from fabric_defect.config import ClassifierConfig, ConfigError
from fabric_defect.constants import LABELS, SUPPORTED_CLASSIFIERS
from fabric_defect.models import build_classifier


@pytest.mark.parametrize("name", SUPPORTED_CLASSIFIERS)
def test_each_classifier_fits_and_outputs_probabilities(name):
    rng = np.random.default_rng(3)
    features = rng.normal(size=(40, 6))
    labels = np.array(["normal", "defect"] * 20)
    features[labels == "defect"] += 1.0
    params = {"n_estimators": 10} if name == "random_forest" else {}

    model = build_classifier(ClassifierConfig(name=name, params=params), seed=11)
    model.fit(features, labels)

    predictions = model.predict(features)
    probabilities = model.predict_proba(features)
    assert set(predictions).issubset(set(LABELS))
    assert probabilities.shape == (40, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_unknown_classifier_name_is_rejected():
    with pytest.raises(ConfigError, match="classifier.name 不受支持"):
        ClassifierConfig(name="unknown")


def test_invalid_classifier_params_are_rejected():
    config = ClassifierConfig(name="svm", params={"not_a_real_parameter": 1})

    with pytest.raises(ValueError, match="参数无效"):
        build_classifier(config, seed=1)
