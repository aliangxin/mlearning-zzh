"""分类器工厂：特征标准化 + scikit-learn 分类器。"""

from __future__ import annotations

from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import ClassifierConfig


def build_classifier(config: ClassifierConfig, seed: int) -> Pipeline:
    """构建未训练的 Pipeline；随机种子统一来自实验配置。"""

    name = config.name
    raw_params: dict[str, Any] = dict(config.params)
    try:
        if name == "svm":
            options = {
                "C": 1.0,
                "kernel": "rbf",
                "class_weight": "balanced",
                **raw_params,
                "random_state": seed,
            }
            # scikit-learn 1.9 起 SVC(probability=True) 已弃用；
            # 用内部交叉验证校准输出概率，同时保留 decision_function。
            estimator: Any = CalibratedClassifierCV(
                estimator=SVC(**options),
                method="sigmoid",
                cv=5,
                ensemble=False,
            )
        elif name == "logistic_regression":
            options = {
                "max_iter": 2000,
                "class_weight": "balanced",
                **raw_params,
                "random_state": seed,
            }
            estimator = LogisticRegression(**options)
        elif name == "random_forest":
            options = {
                "n_estimators": 200,
                "class_weight": "balanced",
                "n_jobs": 1,
                **raw_params,
                "random_state": seed,
            }
            estimator = RandomForestClassifier(**options)
        elif name == "knn":
            options = {"n_neighbors": 5, **raw_params}
            estimator = KNeighborsClassifier(**options)
        else:  # 配置校验通常会先拦截；保留防御性错误。
            raise ValueError(f"未知分类器：{name!r}")
    except TypeError as exc:
        raise ValueError(f"分类器 {name!r} 的参数无效：{exc}") from exc
    return Pipeline([("scaler", StandardScaler()), ("classifier", estimator)])
